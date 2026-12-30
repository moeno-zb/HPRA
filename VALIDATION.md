# Local validation

The full-method-only cleanup was verified on 2026-12-15 with a fresh two-stage
CPU training/HRM run and standalone strict checkpoint evaluation. Paired-replay
comparison helpers were removed only from this release; original research
sources and the earlier source archive remain available for recovery.

After renaming the encoder directories, all eight asset hashes, Python syntax,
and the real-model CPU smoke passed again, including CSI pickle loading.

After the HPRA naming update, syntax compilation, the canonical wrapper dry-run,
and the real-model CPU forward/backward and historical-isolation smoke were
rechecked successfully. Existing state-dictionary checkpoint keys are unchanged.

- Python syntax compilation passed for all packaged modules.
- Full-method wrapper dry-run passed (five stages with 5% HRM).
- After removing ablation branches, all five routes retain exactly the same
  state-dictionary keys and initialized tensor values as the previous full
  configuration under seed 3407.
- All eight initialization assets passed SHA-256 verification.
- CPU real-model smoke passed: 843 base state tensors matched, finite forward
  and backward, frozen base gradients, and unchanged historical RGB prediction
  after registering the next route.
- Two-stage CPU smoke on two examples per split passed: RGB acquisition,
  depth acquisition, historical RGB replay (one example, one epoch), validation
  checkpoint selection and final testing. Trainable parameters: 38,932/route.
- Standalone strict checkpoint reload and evaluation passed on the two-stage
  smoke checkpoint. This uses temporary small-data outputs, not benchmark results.
- Source scan found no Chinese characters or hard-coded original user paths
  in Python, Markdown or YAML sources.

These checks validate execution, not full benchmark reproduction or statistical
equivalence. Original experiments and active training jobs were not modified.
Only the new release excludes copied, unused ER/DER++ helper implementations;
their originals remain in the research tree. No experiment data were deleted.
