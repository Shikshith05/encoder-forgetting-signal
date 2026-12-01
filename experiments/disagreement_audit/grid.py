"""Run only the two mixed CLIP predictions needed for the old-task audit."""
from experiments.encoder_release_gate.grid import build, checkpoint, collect, predict
from experiments.encoder_signal_next.grid import adapt, main, write
from src.finetune import seed_everything


def run_seed(model, initial, domains, seed, device, output, reserve_size, *, split_offset=0):
    seed_everything(seed)
    indices = {name: task.indices(seed + split_offset, reserve_size) for name, task in domains.items()}
    write(output / f"split-{seed}.json", indices)
    for old in domains.values():
        pending = [(new, output / f"pair-{seed}-{old.name}-{new.name}.json")
                   for new in domains.values() if new.name != old.name]
        pending = [(new, path) for new, path in pending if not path.exists()]
        if not pending:
            continue
        model.load_state_dict(initial, strict=True)
        adapt(model, old, indices[old.name]["train"], device, 1e-5)
        source = checkpoint(model)
        before = collect(model, old, indices, "test", device)

        for new, path in pending:
            model.load_state_dict(source, strict=True)
            adapt(model, new, indices[new.name]["train"], device, 3e-5)
            after = collect(model, old, indices, "test", device)
            features = {0.0: before, 1.0: after}
            write(path, {"O": old.name, "N": new.name, "seed": seed,
                         "disagreement_audit": {
                             "pf": predict(features, (0.0, 1.0)).tolist(),
                             "fp": predict(features, (1.0, 0.0)).tolist(),
                             "label": before[2].tolist(),
                         }})
            print(f"Seed {seed} {old.name}->{new.name}: wrote {path.name}", flush=True)
    model.load_state_dict(initial, strict=True)


if __name__ == "__main__":
    main(build, reserve_size=768, seed_runner=run_seed)
