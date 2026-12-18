"""LoRA для Qwen3.5. По умолчанию выполняется только проверка, без полной эпохи."""
import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

import psutil
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import Qwen3_5ForCausalLM

from prepare import CACHE, LIMIT, MODEL

GIB = 1024**3
RESERVE = 3 * GIB
SEED = 42
GROUP = 8
OUT = Path("outputs/checkpoints/qwen35")
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def batches(samples):
    rng = random.Random(SEED)
    indices = list(range(len(samples)))
    rng.shuffle(indices)
    indices.sort(key=lambda i: len(samples[i][0]) // 32)
    groups = [indices[i:i + GROUP] for i in range(0, len(indices), GROUP)]
    rng.shuffle(groups)
    return groups


def make_model(layers):
    base, info = Qwen3_5ForCausalLM.from_pretrained(
        MODEL, local_files_only=True, use_kernels=False, dtype=torch.bfloat16, attn_implementation="sdpa",
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(str(info)[:800])
    base.config.use_cache = False
    count = base.config.num_hidden_layers
    cfg = LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=["q_proj", "v_proj", "in_proj_qkv", "out_proj"],
        layers_to_transform=list(range(count - layers, count)), layers_pattern="layers",
    )
    model = get_peft_model(base, cfg).to("cuda").train()
    model.print_trainable_parameters()
    return model


def configure_memory(model, offload):
    base = model.get_base_model()
    base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False},
                                         offload=offload)
    base.disable_input_require_grads()
    for block in base.model.layers:
        # Не сохраняем входы полностью замороженных нижних слоёв.
        block.gradient_checkpointing = any(p.requires_grad for p in block.parameters())
    model.offloading = offload


def loss_for_batch(model, batch, pad, eos):
    # Вход заканчивается последним токеном цены. На нём предсказываем EOS.
    width = max(len(ids) for ids, _ in batch)
    assert width <= LIMIT
    inputs, mask, rows, columns, targets = [], [], [], [], []
    for row, (ids, n) in enumerate(batch):
        length = len(ids)
        inputs.append(ids + [pad] * (width - length))
        mask.append([1] * length + [0] * (width - length))
        rows.extend([row] * n)
        columns.extend(range(length - n, length))
        targets.extend(ids[length - n + 1:] + [eos])
    # LoRA встроена в блоки трансформера. Словарь проецируем только для ответа.
    lm = model.get_base_model()
    hidden = lm.model(input_ids=torch.tensor(inputs, device="cuda"),
                      attention_mask=torch.tensor(mask, device="cuda"), use_cache=False).last_hidden_state
    logits = lm.lm_head(hidden[rows, columns])
    return torch.nn.functional.cross_entropy(logits.float(), torch.tensor(targets, device="cuda"),
                                             reduction="sum")


def cpu_copy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu", copy=True)
    if isinstance(x, dict):
        return {k: cpu_copy(v) for k, v in x.items()}
    if isinstance(x, list):
        return [cpu_copy(v) for v in x]
    return x


def save(path, model, opt, signature, step, mode):
    state = dict(signature=signature, step=step, mode=mode,
                 weights=cpu_copy(get_peft_model_state_dict(model)),
                 optimizer=cpu_copy(opt.state_dict()), cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state())
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def restore(path, model, opt, signature):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["signature"] != signature:
        raise ValueError("Изменились данные или параметры LoRA. Выберите другой запуск.")
    result = set_peft_model_state_dict(model, state["weights"])
    assert not result.unexpected_keys and not any("lora_" in k for k in result.missing_keys)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"], state["mode"]


def free_vram():
    free, _ = torch.cuda.mem_get_info()
    return free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()


def backward(model, group, data, size, offload):
    count = sum(n for _, n in group)
    total = torch.zeros((), device="cuda")
    for start in range(0, len(group), size):
        if offload and psutil.virtual_memory().available < 6 * GIB:
            raise RuntimeError("Мало RAM для переноса активаций. Закройте лишние программы.")
        # При включённом checkpointing сохраняются в основном входы блоков.
        loss = loss_for_batch(model, group[start:start + size], data["pad"], data["eos"]) / count
        loss.backward()
        total += loss.detach()
    norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                          1.0, error_if_nonfinite=True, foreach=False)
    return total.item(), norm.item()


def update(model, opt, group, data, modes, mode):
    while True:
        size, offload = modes[mode]
        if offload and not model.offloading:
            configure_memory(model, True)
        opt.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        start_free = free_vram()
        before = torch.cuda.memory_allocated()
        try:
            if start_free < RESERVE:
                raise torch.cuda.OutOfMemoryError("Мало свободной VRAM до начала шага")
            loss, norm = backward(model, group, data, size, offload)
            peak = torch.cuda.max_memory_allocated()
            if start_free - (peak - before) < RESERVE or free_vram() < RESERVE:
                raise torch.cuda.OutOfMemoryError("Достигнут резерв VRAM")
            break
        except torch.cuda.OutOfMemoryError:
            if mode + 1 >= len(modes):
                raise
            mode += 1
        # Выходим из except до очистки, чтобы освободить ссылки из traceback.
        opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        print("Retry entire group:", modes[mode], flush=True)
    # При ошибке самого optimizer.step восстанавливаемся с диска, без двойного шага.
    opt.step()
    opt.zero_grad(set_to_none=True)
    return mode, loss, norm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Обучить одну эпоху")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--micro", type=int, choices=[1, 2, 4, 8], default=4)
    parser.add_argument("--layers", type=int, choices=[4, 8, 16, 32], default=8)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--steps", type=int, default=6, help="Число шагов замера")
    parser.add_argument("--offload", action="store_true", help="Сразу переносить активации в RAM")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Нужна CUDA с BF16")
    if min(args.save_every, args.steps) < 1:
        parser.error("Нужны положительные интервалы")
    torch.manual_seed(SEED)
    folder = OUT / (f"train-{args.layers}" if args.train else "probe")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "resume.pt"
    if args.train and path.exists() and not args.resume:
        parser.error("Уже есть чекпойнт. Используйте --resume.")
    raw = CACHE.read_bytes()
    signature = (hashlib.sha256(raw).hexdigest(), args.layers, SEED, GROUP, REVISION)
    data = json.loads(raw)
    del raw
    samples = data["samples"]
    groups = batches(samples)
    model = make_model(args.layers)
    configure_memory(model, args.offload)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01, foreach=False)
    modes = [(8, False), (4, False), (2, False), (1, False), (1, True)]
    mode = modes.index((1, True) if args.offload else (args.micro, False))
    start = 0
    if args.resume:
        start, previous = restore(path, model, opt, signature)
        mode = max(previous, mode)
    elif args.train:
        save(path, model, opt, signature, 0, mode)
    if not args.train:
        # Для замера берём группы разной длины в пропорциях обучающей выборки.
        groups.sort(key=lambda g: max(len(samples[i][0]) for i in g))
        n = min(args.steps, len(groups))
        selected = [groups[int((j + 0.5) * len(groups) / n)] for j in range(n)]
        groups[:n] = selected
        longest = max(samples, key=lambda x: len(x[0]))
        width = max(n for _, n in samples)
        stress = [(longest[0], width)] * GROUP
        print("Stress:", len(longest[0]), width, "initial free GiB", free_vram()/GIB, flush=True)
        mode, loss, norm = update(model, opt, stress, data, modes, mode)
        print("Stress peak GiB", torch.cuda.max_memory_allocated()/GIB, "norm", norm, flush=True)
        assert math.isfinite(loss) and norm > 0
        save(path, model, opt, signature, 0, mode)
        param = next(p for p in params if p.detach().count_nonzero().item())
        expected = param.detach().cpu().clone()
        with torch.no_grad():
            param.zero_()
        opt.state.clear()
        start, mode = restore(path, model, opt, signature)
        assert torch.equal(expected, param.detach().cpu()) and opt.state
        print("Restore OK", flush=True)
    stop = len(groups) if args.train else min(args.steps, len(groups))
    tick = time.monotonic()
    for i in range(start, stop):
        group = [samples[j] for j in groups[i]]
        mode, loss, norm = update(model, opt, group, data, modes, mode)
        if args.train and ((i+1) % args.save_every == 0 or i+1 == stop):
            save(path, model, opt, signature, i+1, mode)
        if not args.train or i == start or (i+1) % 10 == 0:
            dt = (time.monotonic() - tick) / (i + 1 - start)
            print(f"{i+1}/{len(groups)} micro={modes[mode]} loss={loss:.4f} norm={norm:.3f} "
                  f"peak={torch.cuda.max_memory_allocated()/GIB:.2f}GiB "
                  f"free={free_vram()/GIB:.2f}GiB ram={psutil.virtual_memory().available/GIB:.1f}GiB "
                  f"{dt:.2f}s/step epoch={dt*len(groups)/3600:.2f}h", flush=True)
    if args.train:
        model.save_pretrained(folder / "adapter", save_embedding_layers=False)


if __name__ == "__main__":
    main()
