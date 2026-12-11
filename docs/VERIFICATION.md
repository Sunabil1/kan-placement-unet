# Local verification record

The December 11 staging check used Python 3.9.6 and CPU PyTorch 2.2.2 on macOS. The archived GPU stack is described in the reproduction guide.

| Check | Command | Observed result | Status |
|---|---|---|---|
| Python syntax | `python -m compileall -q models additional_research analysis tests` | Current entry points and vendored runtime modules compile | Passed |
| Metrics | `python additional_research/scripts/test_metrics.py` | Three tests for empty masks, displacement and component splitting | Passed |
| Core constructors and inference | `python additional_research/scripts/campaign.py --architecture-test` | All four architectures returned 1 × 1 × 64 × 64 finite logits and expected parameter counts | Passed |
| Synthetic end-to-end | `python tests/synthetic_smoke.py` | Loader, optimizer step, strict checkpoint reload, saved predictions and evaluation CSV | Passed |
| Follow-up CLI import | `python additional_research/extension/train_followup.py --help` | Training and selected-checkpoint options rendered | Passed |
| Archived aggregation | `python analysis/summarize.py` | 153 controlled and 36 external records, three seeds per cohort, and exact match to the bundled summary | Passed |
| CVC manifest membership | Expand and sort frame ranges in each of the three manifests | Each split assigns all 612 IDs exactly once | Passed |
| Original checkpoints, medical datasets and long GPU runs | Requires authorized inputs and Linux CUDA | Compatible GPU and original data were not exercised in this local verification | Pending |
| Public clean-clone and hosted CI | Requires published remote | Local Git branch is main | Pending |

Archived placement architecture, spline implementation and loss hashes matched the original authenticated dependency records. Paths were made portable in the copied launcher and input manifest. Changes to the staged evaluation interface require an end-to-end validation run before claiming independent reproduction of the thesis.
