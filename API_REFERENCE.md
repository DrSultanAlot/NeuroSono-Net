# NeuroSono-Net API Reference

---

## `src.model`

### `NeuroSonoNet(in_channels, branch_channels, attention_dim, num_classes, reduction)`
Full NeuroSono-Net model.

| Arg | Default | Description |
|---|---|---|
| `in_channels` | 1 | Image channels (1=grayscale) |
| `branch_channels` | 64 | Feature channels per multi-scale branch |
| `attention_dim` | 128 | Projection dim for scale-fusion attention (d) |
| `num_classes` | 5 | Diagnostic categories |
| `reduction` | 16 | Channel attention reduction ratio r |

**`forward(x)`** → `(logits [B,C], attended [B,C,H/2,W/2])`

### `build_neurosononet(config: dict)` → `NeuroSonoNet`
Factory from config dict.

---

## `src.privacy`

### `clip_gradients(gradients, clip_norm)` → `List[Tensor]`
Per-sample gradient clipping (Equations 10–11).

### `compute_noise_scale(clip_norm, epsilon, delta)` → `float`
Analytic Gaussian mechanism bound (Equation 13).

### `compute_rdp_epsilon(n_samples, batch_size, noise_multiplier, n_steps, delta)` → `(float, float)`
Approximate RDP accountant. Returns `(epsilon, best_order)`.

### `PrivacyAccountant(target_epsilon, delta, n_samples, batch_size, noise_multiplier, local_epochs)`
Tracks cumulative privacy spend across rounds.

- `.step(n_rounds)` → `epsilon_spent`
- `.budget_exhausted` → `bool`
- `.summary()` → `dict`

---

## `src.federated`

### `secure_aggregate(local_updates, partition_sizes)` → `Dict[str, Tensor]`
Weighted federated aggregation (Equation 14). Simulates additive secret sharing.

### `adaptive_threshold(tau0, beta, t, T)` → `float`
Computes τ_t = τ_0 · exp(−β·t/T) (Equation 17).

### `FederatedTrainer`
Algorithm 1 orchestrator.

**Constructor args:** `global_model, partition_loaders, partition_sizes, n_rounds=100, local_epochs=5, lr=1e-3, clip_norm=1.0, noise_multiplier=1.1, epsilon=1.0, delta=1e-5, tau0=0.01, beta=1.0, device="cuda"`

**`.run(eval_loader, evaluator)`** → `nn.Module` (final global model)

---

## `src.evaluate`

### `get_predictions(model, loader, device)` → `(y_true, y_pred, y_proba)`
Run model inference over a DataLoader.

### `compute_metrics(y_true, y_pred, y_proba)` → `dict`
Returns: `accuracy, sensitivity, specificity, f1_score, auc_roc, per_class, confusion_matrix`.

All aggregate metrics are weighted averages proportional to class frequency (Table 2).
AUC-ROC uses one-vs-rest macro strategy (Table 2, Section IV.B).

### `bootstrap_ci(y_true, y_pred, y_proba, n_bootstrap=1000)` → `dict`
Stratified bootstrap 95% CI for accuracy and AUC-ROC (Table 2 footnote).

### `mcnemar_test(y_true, y_pred_a, y_pred_b)` → `dict`
Continuity-corrected McNemar's test (Table 2 footnote, χ²=47.3, p<0.001).

### `Evaluator(device)`
Convenience wrapper: `.evaluate(model, loader)` and `.full_report(model, loader)`.

---

## `src.preprocessing`

### `CLAHETransform(clip_limit=2.0, tile_grid_size=(8,8))`
torchvision-compatible PIL transform. Applies CLAHE per Reference [30].

### `ZScoreNormalize(epsilon=1e-8)`
torchvision-compatible tensor transform. Applies Equation 1.

### `get_train_transforms(image_size=224, clip_limit=2.0)` → `Compose`
### `get_val_transforms(image_size=224, clip_limit=2.0)` → `Compose`

---

## `src.data_loader`

### `UltrasoundDataset(annotation_file, data_root, transform)`
Generic dataset reading from annotation JSON.

### `PartitionBuilder(full_dataset, seed=42)`
Builds 5 non-IID partitions (Table 1). **`.build()`** → `Dict[str, Subset]`.

### `get_partition_loaders(partitions, batch_size=32, num_workers=4, val_split=0.1, seed=42)`
Returns `(train_loaders, val_loaders, partition_sizes)`.
