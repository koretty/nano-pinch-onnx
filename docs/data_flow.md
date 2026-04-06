# Data Flow

データの流れ（設定 -> 前処理 -> モデル -> データセット -> 学習 -> 出力）を、現行実装の契約に合わせて示します。

- 入力: src/config.py の ExperimentConfig
- 前処理: src/data/preprocess.py の関数合成
- 実行主体: src/train.py
- データ供給: src/data/dataset.py（分割済みTensorから tf.data を構築）
- 学習: src/utils/trainer.py
- 出力: 学習履歴と最終メトリクス表示

```mermaid
graph TD
    A[train.py main] --> B[get_config]
    A --> C[build_default_preprocess]
    A --> D[build_model()]

    D --> E[input_shape / num_classes を取得]
    B --> F[_build_synthetic_split(train/val)]
    E --> F
    F --> G[build_train_val_datasets(train_x, train_y, val_x, val_y, batch_size, shuffle_buffer_size, preprocess_fn)]

    G --> H[DatasetBundle(train_ds, val_ds, train_epoch_steps, val_epoch_steps)]
    D --> I[tf.keras.Model]
    J[build_default_optimizer] --> K[Trainer]
    L[build_default_loss] --> K
    M[build_default_metrics] --> K
    H --> K
    I --> K

    K --> N[model.compile]
    N --> O[model.fit]
    O --> P[TrainResult.history]
    P --> Q[final metrics print]
```


モデル構成グラフ（models/model.py 実装準拠）:

```mermaid
graph LR
    I[Input 64x64x1] --> C1[Conv2D 16, k3 s2, ReLU]
    C1 --> C2[SeparableConv2D 32, k3 s2, ReLU]
    C2 --> C3[SeparableConv2D 64, k3 s2, ReLU]
    C3 --> G[GlobalAveragePooling2D]
    G --> D1[Dense 32, ReLU]
    D1 --> O[Dense 4, Sigmoid]
```