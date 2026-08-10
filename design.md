# 深層強化学習 実験基盤 設計書

## 0. 目的・要件サマリ

- コアライブラリ: **Stable-Baselines3 (SB3)**
- 実験管理: **Hydra**
- ロギング/可視化: **Weights & Biases (wandb)**
- 対象タスク: **Gymnasium / MiniGrid**
- 観測形式: **状態ベース / 画像ベースをconfigで切り替え可能**
- 再現性: **seed値による完全な再現**
- 探索テーマ: **ε-greedyの減衰スケジューリングを実験変数として比較したい**
- アルゴリズム: **価値ベース（DQN系）と方策ベース（PPO/A2C系）の両方を同一基盤で回す**
- 拡張性: **新しいアルゴリズムを後から追加しやすい構造にする**
- スイープ: **Hydra multirun と wandb sweeps を併用する**

設計方針: 「アルゴリズムが変わっても環境が変わっても探索スケジュールが変わっても `train.py` 本体は変更しない」。すべての可変要素は Hydra の config group とレジストリパターンで注入する。

---

## 1. ディレクトリ構成

```
project/
├── configs/
│   ├── config.yaml                # defaultsリスト（各config groupを合成するエントリ）
│   ├── algorithm/
│   │   ├── dqn.yaml                # value-based
│   │   ├── ppo.yaml                # policy-based
│   │   └── a2c.yaml                # policy-based
│   ├── env/
│   │   ├── minigrid_state.yaml     # obs_type: state
│   │   └── minigrid_image.yaml     # obs_type: image
│   ├── exploration/
│   │   ├── linear.yaml
│   │   ├── exponential.yaml
│   │   └── constant.yaml
│   ├── training/
│   │   └── default.yaml            # total_timesteps, n_envs, eval頻度など
│   └── wandb/
│       └── default.yaml            # project名, entity, tagsなど
├── sweep.yaml                       # wandb sweep定義（連続値ハイパラ探索用）
├── src/
│   ├── envs/
│   │   ├── factory.py               # obs_typeに応じてwrapper・policy種別を自動選択
│   │   └── wrappers.py
│   ├── algos/
│   │   ├── registry.py              # ALGO_REGISTRY（アルゴリズム追加ポイント）
│   │   ├── base.py                  # BaseAlgoAdapter（抽象インターフェース）
│   │   ├── dqn_adapter.py
│   │   ├── ppo_adapter.py
│   │   └── a2c_adapter.py
│   ├── exploration/
│   │   └── schedules.py             # callable(progress_remaining) -> eps / ent_coef
│   ├── callbacks/
│   │   └── logging_callback.py      # 探索パラメータの推移をwandbに記録
│   ├── utils/
│   │   └── seeding.py               # seed一元管理
│   └── train.py                     # @hydra.main エントリポイント
└── outputs/                          # Hydra管理下の実行ログ・モデル・resolved config
```

---

## 2. アルゴリズム拡張の仕組み（レジストリパターン）

`train.py` は `cfg.algorithm.name` の文字列からレジストリを引くだけで、個別アルゴリズムの実装詳細を知らない。

```python
# src/algos/registry.py
ALGO_REGISTRY = {}

def register_algo(name):
    def wrapper(cls):
        ALGO_REGISTRY[name] = cls
        return cls
    return wrapper
```

```python
# src/algos/base.py
class BaseAlgoAdapter(ABC):
    @abstractmethod
    def build_model(self, env, cfg) -> BaseAlgorithm: ...

    @abstractmethod
    def apply_exploration_schedule(self, model, schedule_fn) -> None:
        """value-based: model.exploration_schedule に注入
           policy-based: ent_coefスケジュールとして注入 等"""
```

```python
# src/algos/dqn_adapter.py
@register_algo("dqn")
class DQNAdapter(BaseAlgoAdapter):
    def build_model(self, env, cfg):
        return DQN(policy=cfg.policy, env=env, **cfg.hparams)

    def apply_exploration_schedule(self, model, schedule_fn):
        model.exploration_schedule = schedule_fn  # SB3内部はただのcallable
```

```python
# src/algos/ppo_adapter.py
@register_algo("ppo")
class PPOAdapter(BaseAlgoAdapter):
    def build_model(self, env, cfg):
        return PPO(policy=cfg.policy, env=env, **cfg.hparams)

    def apply_exploration_schedule(self, model, schedule_fn):
        # ent_coefをスケジュール化（探索⇔活用の対応物として）
        model.ent_coef = schedule_fn(model._current_progress_remaining)
        # 実際はcallback内で毎stepに評価し model.ent_coef を更新する
```

**新規アルゴリズム追加時の作業**: `configs/algorithm/xxx.yaml` を1つ書く + `src/algos/xxx_adapter.py` を1つ書いて `@register_algo("xxx")` を付ける。他のファイルは無変更。

---

## 3. 観測切り替え（state / image）

`env.obs_type: state | image` の1フラグで、wrapperとpolicy種別を自動的に対応させる。

```python
# src/envs/factory.py
def make_env(cfg):
    env = gym.make(cfg.env.id)
    if cfg.env.obs_type == "image":
        env = ImgObsWrapper(env)          # (7,7,3) 画像観測
        policy = "CnnPolicy"
    elif cfg.env.obs_type == "state":
        env = FlatObsWrapper(env)         # 既存ラッパーでフラット化
        policy = "MlpPolicy"
    return env, policy
```

画像観測は SB3 の `VecTransposeImage` が自動でCHW変換を行うため、ユーザー側での追加実装は不要。`policy` は factory の戻り値としてそのまま `cfg.algorithm.policy` を上書きする形にし、「画像設定なのにMlpPolicyのままだった」という事故を構造的に防ぐ。

---

## 4. ε-greedy減衰スケジュール（探索と活用のバランス実験）

SB3のDQNは内部で `model.exploration_schedule: Callable[[float], float]`（`progress_remaining`(1→0) を受けて `eps` を返す）を持つだけなので、**サブクラス化せずに学習開始前に差し替え可能**。

```python
# src/exploration/schedules.py
def linear_schedule(initial_eps, final_eps, fraction):
    def fn(progress_remaining):
        progress = 1 - progress_remaining
        if progress > fraction:
            return final_eps
        return initial_eps + progress / fraction * (final_eps - initial_eps)
    return fn

def exponential_schedule(initial_eps, final_eps, decay_rate):
    def fn(progress_remaining):
        progress = 1 - progress_remaining
        return final_eps + (initial_eps - final_eps) * math.exp(-decay_rate * progress)
    return fn

def constant_schedule(eps):
    return lambda progress_remaining: eps
```

`configs/exploration/*.yaml` で種類とパラメータを指定 → `train.py` で該当関数を組み立て → `algo_adapter.apply_exploration_schedule(model, schedule_fn)` で注入。

**方策ベース(PPO/A2C)への対応**: ε-greedyに相当する仕組みがないため、探索⇔活用の対応実験として `ent_coef`（エントロピー係数）を同じ形式のスケジュール関数でconfig化する。これにより「価値ベースのε減衰」と「方策ベースのentropy減衰」を同じ実験デザイン（linear/exponential/constant）で横並びに比較できる。

いずれのスケジュールも `LoggingCallback` で毎ステップ（または一定間隔）に現在値をwandbへ記録し、学習曲線と並べて可視化する。

---

## 5. 再現性

- `set_random_seed(cfg.seed)`（SB3ユーティリティ。python/numpy/torchのseedを一括設定）
- `env.reset(seed=cfg.seed)` および `env.action_space.seed(cfg.seed)`
- 並列環境（`SubprocVecEnv`等）は `base_seed + env_rank` で各サブ環境のseedを決定的に導出
- `cfg.training.deterministic_torch: bool` で `torch.use_deterministic_algorithms` のON/OFFを切替可能（再現性 vs 速度のトレードオフを明示）
- Hydraが自動保存する resolved config（`outputs/.../\.hydra/config.yaml`）+ gitコミットハッシュ + 依存パッケージのバージョン一覧を各runディレクトリに保存し、完全な再実行性を担保する

---

## 6. Hydra multirun と wandb sweeps の役割分担

同時に「外側の制御ループ」にすると衝突するため、対象を分ける。

| 用途 | ツール | 例 |
|---|---|---|
| 離散的・網羅的な条件比較（algorithm種別 × exploration種別 × obs_type × seed） | **Hydra multirun**（`hydra-joblib-launcher`で並列化） | `python src/train.py -m algorithm=dqn,ppo exploration=linear,exponential,constant seed=1,2,3` |
| 連続値ハイパラの探索（learning_rate, gamma, batch_sizeなど、Bayes/Random search） | **wandb sweep** | `wandb sweep sweep.yaml` → `wandb agent <sweep_id>` |

wandb sweep側は、`command` でHydraのCLIオーバーライド構文をそのまま呼び出す形にすることで、内部の設定合成は常にHydraに一本化する：

```yaml
# sweep.yaml
method: bayes
metric: {name: eval/mean_reward, goal: maximize}
parameters:
  algorithm.hparams.learning_rate: {min: 1e-5, max: 1e-3, distribution: log_uniform_values}
  algorithm.hparams.gamma: {min: 0.9, max: 0.999}
command:
  - python
  - src/train.py
  - algorithm=dqn
  - env=minigrid_state
  - ${args_no_hyphens}
```

つまり「wandb agentが1プロセスずつ起動 → 内部でHydraが単発configを合成 → SB3で学習」という素直な入れ子構造にし、Hydra multirunの大量run群とは競合しない。両方とも wandb 側では `group` タグに hydra job名 / sweep ID を付けて後から絞り込めるようにする。

run名の命名規則: `{algorithm}_{env}_{obs_type}_{exploration}_{seed}`（自動生成し、wandbのrun name / group双方に反映）

---

## 7. Hydra × wandb 連携の実装ポイント

```python
# src/train.py（概要）
@hydra.main(config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    set_seed_everything(cfg.seed)
    wandb.init(
        project=cfg.wandb.project,
        config=OmegaConf.to_container(cfg, resolve=True),
        group=cfg.wandb.group,
        tags=cfg.wandb.tags,
        name=make_run_name(cfg),
        sync_tensorboard=True,
    )

    env, policy = make_env(cfg)
    algo = ALGO_REGISTRY[cfg.algorithm.name]()
    model = algo.build_model(env, cfg)
    schedule_fn = build_schedule(cfg.exploration)
    algo.apply_exploration_schedule(model, schedule_fn)

    model.learn(
        total_timesteps=cfg.training.total_timesteps,
        callback=[WandbCallback(), LoggingCallback(schedule_fn)],
    )
```

- `hydra.job.chdir=False` を設定し、カレントディレクトリの混乱を避ける。モデル保存先・wandb run dirはHydraの `outputs/${now:%Y-%m-%d}/${now:%H-%M-%S}` を明示的に参照する形にする。

---

## 8. 依存パッケージ（想定）

```
stable-baselines3[extra]
sb3-contrib          # 将来QR-DQN等を追加する場合に備えて先に入れておく
gymnasium
minigrid
hydra-core
hydra-joblib-launcher
wandb
omegaconf
```

---

## 9. 未確定・Cursor実装時に決める余地がある点

- `training/default.yaml` の具体的なハイパラ（total_timesteps, eval頻度, n_envs数）
- `LoggingCallback` の記録粒度（毎step / 一定interval）
- MiniGridの具体的な環境ID（`MiniGrid-Empty-8x8-v0` 等、どのタスクセットで比較実験するか）
- 評価用の別envを用意するか（`EvalCallback`との組み合わせ）
