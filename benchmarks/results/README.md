# Measured results

`bash scripts/run_all.sh` writes one folder per GPU:

```
benchmarks/results/<GPU_name>/
├── environment.txt   # date, commit, nvcc, driver, clocks, memory
├── summary.txt       # one line per program: status, seconds, correctness verdict
└── <program>.txt     # the full table printed by each lab
```

Commit these folders as they are. Numbers quoted in any README must point to a file here.
