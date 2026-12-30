# Shared models

Each of the 30 defaults pools engine families within one aircraft type. The final column is the highest violation rate among four physical checks on simulated states. Open a card for measured errors, test counts and files. [Architecture](../docs/model.md) · [Validation](../docs/validation.md#interval-trained-phase-models)

The [fleet figure](../docs/img/fleet_accuracy.png) summarizes direct fuel-flow errors by phase. Each card counts distinct test aircraft per row. The same aircraft may contribute to several rows. Compare direct flow and interval burn separately.

## Default ACARS models

| Type | Training measurements | Supported phases | Peak violation rate |
|---|---|---|---:|
| [A20N](a20n/README.md) | Interval burn | climb, cruise | 0.34% |
| [A21N](a21n/README.md) | Interval burn | climb, cruise | 0.37% |
| [A319](a319/README.md) | Direct flow and interval burn | climb, cruise | 0.51% |
| [A320](a320/README.md) | Direct flow and interval burn | climb, cruise | 0.48% |
| [A321](a321/README.md) | Direct flow and interval burn | climb, cruise | 0.61% |
| [A332](a332/README.md) | Interval burn | climb, cruise | 0.07% |
| [A333](a333/README.md) | Interval burn | climb, cruise | 0.41% |
| [A339](a339/README.md) | Interval burn | cruise | 0.19% |
| [A359](a359/README.md) | Interval burn | climb, cruise | 0.26% |
| [B37M](b37m/README.md) | Direct flow | cruise | 0.14% |
| [B38M](b38m/README.md) | Direct flow and interval burn | cruise | 0.22% |
| [B39M](b39m/README.md) | Direct flow | cruise | 0.67% |
| [B737](b737/README.md) | Direct flow and interval burn | climb, cruise | 0.30% |
| [B738](b738/README.md) | Direct flow and interval burn | climb, cruise | 0.44% |
| [B739](b739/README.md) | Direct flow and interval burn | climb, cruise | 0.36% |
| [B744](b744/README.md) | Direct flow and interval burn | cruise | 0.05% |
| [B748](b748/README.md) | Direct flow | cruise | 0.01% |
| [B752](b752/README.md) | Direct flow | climb, cruise | 0.00% |
| [B763](b763/README.md) | Direct flow | climb, cruise | 0.05% |
| [B764](b764/README.md) | Direct flow | cruise | 0.38% |
| [B772](b772/README.md) | Direct flow and interval burn | climb, cruise | 0.17% |
| [B77W](b77w/README.md) | Interval burn | climb, cruise | 0.22% |
| [B788](b788/README.md) | Direct flow | cruise | 0.37% |
| [B789](b789/README.md) | Direct flow and interval burn | climb, cruise | 0.46% |
| [B78X](b78x/README.md) | Direct flow and interval burn | climb, cruise | 0.74% |
| [E170](e170/README.md) | Direct flow | cruise | 0.74% |
| [E190](e190/README.md) | Direct flow | cruise | 0.17% |
| [E195](e195/README.md) | Direct flow | cruise | 0.06% |
| [E75L](e75l/README.md) | Direct flow | cruise | 0.09% |
| [E75S](e75s/README.md) | Direct flow | cruise | 0.22% |

## Recorder and Acropole models

Select the [A320 recorder](a320/README.md#recorder-model) with `tier="recorder"`. Experimental Acropole models require `tier="acropole"`.

[A320](a320/README.md) · [A332](a332/README.md) · [AT76](at76/README.md) · [B738](b738/README.md) · [CRJ7](crj7/README.md) · [CRJX](crjx/README.md) · [E170](e170/README.md) · [E190](e190/README.md)
