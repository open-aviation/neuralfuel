# A320 fuel flow against recorder measurements

On 110 held-out flights from two A320 CFM56-5B aircraft, the Acropole-distilled model had 2.59% mean absolute percentage error in climb, 3.72% in cruise and 14.59% in descent. All models were scored on the same clean-flight, ten-second blocks at or above 10,000 ft. These were the last flights in the recorder dataset's chronological split. Acropole's original training flights are undisclosed, so overlap with either evaluation dataset is unknown. [Recorder split and phase definitions](README.md#training-data) · [Final A320 training record](nf-a320-acropole.json)

| Model | Climb | Cruise | Descent |
|---|---:|---:|---:|
| Test blocks | 12,669 | 44,689 | 7,170 |
| Acropole-distilled NeuralFuel | 2.59% | 3.72% | 14.59% |
| Acropole with the student's still-air inputs | 2.71% | 7.68% | 16.27% |
| NeuralFuel recorder | 1.23% | 1.76% | 7.03% |
| NeuralFuel ACARS | 6.30% | 1.96% | 22.81% |
| AeroX CFM56-5B4 | 1.98% | 2.13% | 42.96% |

The distilled model underestimated measured flow by 1.72% on average in climb, 3.31% in cruise and 4.73% in descent. Summing fuel over each flight's observed phase blocks gave mean absolute percentage errors of 2.14%, 3.01% and 10.27%, respectively. The synthetic training envelope contained 89.8% of climb, 96.5% of cruise and 82.3% of descent blocks. [Recorder results, including errors inside the envelope](nf-a320-acropole.recorder.json)

Holding the recorded cruise states fixed and raising mass by about 2% caused Acropole to predict a fuel-flow decrease greater than 0.1% in 31% of cases. The constrained student had zero such decreases. In descent the corresponding figures were 76% and zero. These paired predictions show where copying Acropole exactly would conflict with the mass constraint. The recordings contain only one measured flow per state. [Paired mass test](nf-a320-acropole.recorder.json)

## Public A320 flight

On Acropole's example flight, we sampled every four seconds and doubled the measured per-engine fuel flow as the source specifies. The distilled model assumes ISA temperature because the recording omits air temperature. The two Acropole rows show the effect of replacing observed groundspeed and speed derivatives with the still-air quantities available to the student. [Acropole example and measurement definition](https://github.com/DGAC/Acropole/blob/b317584a63ded4a26325e951323c9ba36348a7f9/docs/howto/analyse-a-flight.md) · [Public example results](nf-a320-acropole.public-example.json)

| Model | Climb | Cruise | Descent |
|---|---:|---:|---:|
| Four-second samples | 274 | 1,107 | 116 |
| Acropole-distilled NeuralFuel | 3.14% | 2.04% | 17.40% |
| Acropole with the student's still-air inputs | 2.75% | 7.81% | 8.16% |
| Acropole with observed trajectory inputs | 2.49% | 3.75% | 7.19% |

From the repository root, with the pinned Acropole version installed, run either evaluation. Both reports record the checkpoint SHA-256. [Environment and training instructions](../../docs/acropole.md)

```sh
mkdir -p work/acropole
python tools/evaluate_acropole.py --blocks /path/to/blocks.parquet --out work/acropole/a320_recorder.json
python tools/evaluate_acropole.py --public-example /path/to/Acropole/examples/example_flight.csv --out work/acropole/a320_public_example.json
```
