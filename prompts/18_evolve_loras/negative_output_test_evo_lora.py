import sys, tempfile, os, torch
sys.path.insert(0, os.path.dirname(__file__))
from transformers import Qwen3Config, Qwen3ForCausalLM
from peft import PeftModel
import evo_lora as E

torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16)
tmp = tempfile.mkdtemp()
Qwen3ForCausalLM(cfg).save_pretrained(f"{tmp}/m")

L, r, scale, P = 3, 8, 2.0, 5
targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
seqs = [torch.randint(1, 500, (n,)).tolist() for n in [3, 7, 12, 5, 9, 4]]
probe = E.Probe.__new__(E.Probe)
probe.w, probe.b, probe.mean, probe.std, probe.readout = torch.randn(64), 0.3, None, None, "sigmoid"

for position in ["last", "mean"]:
    core = E.load_truncated(f"{tmp}/m", L, "cpu", torch.float32)
    ctx = E.PopCtx()
    D, fs, specs = E.install_pop_lora(core.layers, targets, r, scale, ctx)
    genome = torch.randn(P, D) * fs * 0.5
    chunks = E.make_chunks(seqs, 0, pop_batch=2, max_tokens=60, device="cpu")  # forces several chunks + pop sub-batches
    got = E.evaluate(core, ctx, probe, chunks, len(seqs), genome, 2, position, torch.float32)
    base_got = E.evaluate(core, ctx, probe, chunks, len(seqs), None, 2, position, torch.float32)

    ref = []
    for k in range(P + 1):
        full = Qwen3ForCausalLM.from_pretrained(f"{tmp}/m").eval()
        if k < P:
            E.export_peft(genome[k], specs, r, scale, targets, L, f"{tmp}/m", f"{tmp}/a{k}")
            full = PeftModel.from_pretrained(full, f"{tmp}/a{k}").eval()
        vals = []
        with torch.no_grad():
            for s in seqs:  # unpadded, one at a time
                hs = full(torch.tensor([s]), output_hidden_states=True).hidden_states[L][0]
                vals.append(probe(hs[-1] if position == "last" else hs.mean(0)))
        ref.append(torch.stack(vals).mean())
    ref = torch.stack(ref)
    print(position, "batched:", got.numpy().round(5), "base", round(base_got.item(), 5))
    print(position, "peft ref:", ref[:P].numpy().round(5), "base", round(ref[P].item(), 5))
    assert torch.allclose(got, ref[:P], atol=1e-4), (got, ref)
    assert abs(base_got.item() - ref[P].item()) < 1e-4
    assert got.std() > 1e-3  # individuals actually differ
print("OK: batched population LoRA == PEFT per-adapter reference")
