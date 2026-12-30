# Network Guard Experiment Log

## Recorded baseline

- Data: Monday baseline; Tuesday development.
- Random Forest: 93.9% precision; 81.6% recall.
- Errors: 15 false alerts; 52 missed attack flows.
- Check: Reproduced the earlier results and model hash.

## Multiday development run 1

- Change: Tuesday + Wednesday development data.
- Random Forest: 99.8% precision; 93.1% recall.
- Errors: 6 false alerts; 225 missed attack flows.
- Weakness: SSH recall 44.1%.
- Limit: Different evaluation rows; no direct improvement claim.
- Next: Compare frozen models on the same unused capture.

## Friday frozen comparison

- Test: Same 50,000 Friday DDoS flows; frozen models.
- Random Forest: Both missed all 28,439 attack flows.
- False alerts: Baseline 25; multiday 23.
- Ranking: Multiday average precision 0.952.
- Finding: Better ranking did not produce effective alerts.
- Next: Inspect score distributions and calibration.

- Diagnosis: Multiday median attack score 0.710.
- Highest attack score: 0.767; frozen threshold: 0.914.
- Interpretation: Attack ranking improved, but scores did not
  transfer reliably to the saved alert threshold.