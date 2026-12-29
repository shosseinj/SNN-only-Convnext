# Time-to-first-spike ConvNeXt

[Training model](models/discrete_ttfs_convnext_design_b_gelu.py) · [Evaluator](evaluator.py) · [Checkpoint tests](test/test_checkpoint_metrics.py) · [Related paper](https://doi.org/10.1016/j.mlwa.2026.101008)

The experiments here explore what changes when each spiking neuron can fire at most once in a discrete window. These are follow-up implementations. The paper describes the earlier architecture.

## Spike placement

| Entry point | Spike placement |
| --- | --- |
| [Current trainer](trainer.py) | The internal ConvNeXt path uses continuous activations with GELU. A first-spike neuron converts each block output to events. |
| [Layer-wise variant](models/discrete_ttfs_convnext.py) | The convolution and pointwise stages have their own spiking populations. |

The default readout weights early spikes more heavily, pools the final features and applies a linear classifier. The alternative `ttfs` readout ranks class spikes by time. A silent neuron has timestamp T.

The [integrator tests](test/test_spike_integrator.py) check how the classifier combines events. The [checkpoint tests](test/test_checkpoint_metrics.py) cover the metrics restored for evaluation. For a continuous-time comparison, see the [CIFAR-10 ablation notes](https://github.com/shosseinj/ConvNeXt/blob/main/TTFS_CIFAR10_ABLATION_SUMMARY.md).

## CPU replication check

Use Python 3.12 in a clean environment. This small run checks the training and evaluation path on synthetic images. Its accuracy has no scientific interpretation.

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy
python -m unittest -v test.test_checkpoint_metrics
python trainer.py --model_size nano --synthetic_data --dry_run \
  --batch_size 2 --max_train_batches 2 --max_val_batches 2 \
  --num_workers 0 --output_dir ./results/smoke_test
python evaluator.py --checkpoint ./results/smoke_test/best_checkpoint.pth \
  --device cpu --synthetic_data --batch_size 2 --max_batches 1 --num_workers 0
```

## Interpreting the metrics

The evaluator restores the trainer configuration and checks the state dictionary strictly. The current trainer stores `surrogate_grad_clip` in its configuration. The evaluator uses that marker to distinguish the GELU family from legacy layer-wise checkpoints. Other experimental variants require their own loader.

The model reports aggregate hidden spikes and a fan-out estimate of synaptic operations. Missing per-timestep totals remain null. Timing includes statistics collection and hooks. Energy requires an independent hardware measurement.

See also the [hourly forecasting experiment](https://github.com/shosseinj/probabilistic-load-forecasting/tree/main/spiking) for a separate recurrent spiking model with continuous baselines.

## Upstream attribution

The training utilities and backbone draw on Meta’s [ConvNeXt](https://github.com/facebookresearch/ConvNeXt). The modifications focus on temporal coding, spike propagation and evaluation.
