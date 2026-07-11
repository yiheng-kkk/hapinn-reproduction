# 新增采样方法与模型配置定位指南

这份文档专门回答两个问题：

1. 我想加一个新的采样方法，代码应该从哪里开始改？
2. 这些模型到底在哪里配置，在哪里真正被创建出来？

如果你现在的目标是“先能快速找到入口，再开始改代码”，建议按下面这条链路看。

## 1. 先记住最重要的 6 个文件

- `configs/*.yaml`
  - 每个实验的基础配置都在这里。你改模型宽度、深度、采样器名字、训练步数，第一眼先看这里。
- `hapinn/config.py`
  - 负责加载 YAML、补默认值、处理 `--set a.b.c=value` 这种命令行覆盖。
- `hapinn/problems.py`
  - 问题注册表。`problem.name` 最终会在这里映射成具体 PDE/逆问题类。
- `hapinn/models.py`
  - 模型真正实例化的地方。`model:` 这一段配置最终在这里变成 `MLP` / `PINNSystem`。
- `hapinn/samplers.py`
  - 采样器真正实现和注册的地方。新增采样方法，核心就是改这里。
- `hapinn/train.py`
  - 训练主循环。真正调用 `sampler.maybe_resample(...)` 的地方在这里。

## 2. 训练时的真实调用链

平时一条训练命令大概长这样：

```bash
python3 -m hapinn train --config configs/inverse_poisson_1d_weighted.yaml --set sampler.name=ha
```

它在代码里的调用链是：

1. `hapinn/__main__.py`
   - 把 `python3 -m hapinn train ...` 分发到 `hapinn.train`
2. `hapinn/train.py`
   - `load_config(...)`
   - `apply_overrides(...)`
   - `apply_defaults(...)`
3. `hapinn/workflow.py::build_problem_and_system(...)`
   - `build_problem(config["problem"])`
   - `build_system(problem, config["model"])`
4. `hapinn/samplers.py::build_sampler(...)`
   - 根据 `config["sampler"]["name"]` 创建采样器实例
5. `hapinn/train.py` 训练循环
   - 每步训练后调用 `sampler.maybe_resample(step, residual_points, system)`

所以你可以把职责理解成：

- `configs/*.yaml` 决定“想要什么”
- `hapinn/models.py` 决定“模型怎么造出来”
- `hapinn/samplers.py` 决定“残差点怎么刷新”
- `hapinn/train.py` 决定“什么时候调用这些东西”

## 3. 模型到底在哪里设置

### 3.1 模型超参数配置位置

模型的配置写在每个 YAML 的 `model:` 段里，例如：

```yaml
model:
  width: 20
  depth: 5
  activation: tanh
  use_feature_embedding: false
  fourier_dim: 8
  taylor_order: 3
```

逆问题还会额外带 `parameter_nets`，例如：

```yaml
model:
  parameter_nets:
    - name: source
      width: 20
      depth: 5
      activation: tanh
```

这里的含义是：

- `width` / `depth` / `activation`
  - 主解网络 `solution_net` 的结构
- `use_feature_embedding`
  - 是否启用特征嵌入
- `parameter_nets`
  - 逆问题里额外未知量网络，比如 `source`、`reaction_rate`

### 3.2 模型真正实例化的位置

真正创建模型的地方在：

- `hapinn/models.py::build_system`

这个函数会做两件事：

1. 先按 `model:` 配置创建主网络 `solution_net`
2. 如果 `parameter_nets` 存在，再额外创建字段网络 `field_nets`

最后它们会被装进 `PINNSystem`：

- `system.solution(coords)` 对应主解
- `system.field("source", coords)` 对应逆问题里的未知场

### 3.3 问题和模型为什么是绑在一起的

`hapinn/workflow.py::build_problem_and_system(...)` 里会先建 `problem`，再建 `system`。

这是因为：

- 模型输入维度来自 `problem.input_dim`
- 有些问题会提供 `solution_transform`
- 逆问题是否需要 `parameter_nets` 也和具体 problem 相关

所以如果你只是调网络宽度深度，改 YAML 就行；
如果你要改网络结构本身，去 `hapinn/models.py`。

## 4. 新增采样方法应该改哪几处

假设你要加一个新采样器 `my_sampler`，建议按下面顺序做。

### 第一步：在 `hapinn/samplers.py` 里新增类

最简单的方式是继承 `BaseSampler`，然后实现：

```python
def maybe_resample(self, step: int, current: np.ndarray, system) -> tuple[np.ndarray, ResampleEvent]:
```

这个函数要返回两样东西：

1. 新的残差采样点 `points`
2. 一个 `ResampleEvent`

最小骨架可以长这样：

```python
class MySampler(BaseSampler):
    def maybe_resample(self, step: int, current: np.ndarray, system) -> tuple[np.ndarray, ResampleEvent]:
        period = int(self.config["period"])
        if period <= 0 or step % period != 0:
            return current, ResampleEvent(strategy="none", step=step, details={})

        points = self.problem.sample_residual_points(self.num_points, self._next_seed())
        return points, ResampleEvent(
            strategy="my_sampler",
            step=step,
            details={"num_points": self.num_points},
        )
```

### 第二步：把新采样器注册到 `build_sampler(...)`

还是在 `hapinn/samplers.py` 里，把它加到映射表：

```python
mapping = {
    "fixed": FixedSampler,
    "random_r": RandomResampler,
    "rad": RADSampler,
    "ha": HASampler,
    "my_sampler": MySampler,
}
```

如果这一步不改，即使 YAML 写了 `sampler.name: my_sampler`，运行时也会直接报：

```text
KeyError: Unsupported sampler 'my_sampler'
```

### 第三步：如果有新参数，把默认值补到 `hapinn/config.py`

比如你的新采样器需要：

- `temperature`
- `candidate_size`

那就在 `apply_defaults(...)` 里补上：

```python
cfg["sampler"].setdefault("temperature", 1.0)
cfg["sampler"].setdefault("candidate_size", 4096)
```

这样做的好处是：

- 老配置文件不改也能跑
- 文档里能清楚看到采样器支持哪些参数

### 第四步：在 YAML 或命令行里启用它

可以直接改配置文件：

```yaml
sampler:
  name: my_sampler
  period: 50
  temperature: 1.0
  candidate_size: 4096
```

也可以先不改配置文件，用命令行覆盖试跑：

```bash
python3 -m hapinn train \
  --config configs/inverse_poisson_1d_weighted.yaml \
  --set sampler.name=my_sampler \
  --set output.method_name=my_sampler_debug
```

这里建议同时改 `output.method_name`，因为产物目录名默认跟 `sampler.name` 绑定。你不改它，最后结果可能还落在旧方法名目录里，不容易看。

## 5. 训练过程中采样器是在什么时候生效的

关键位置在：

- `hapinn/train.py`

Adam 阶段每个 step 训练完之后会调用：

```python
residual_points, event = sampler.maybe_resample(step, residual_points, system)
```

如果配置了 L-BFGS，后半段也会继续调用同一个采样器。

这意味着：

- 采样器控制的是 residual collocation points
- 它并不负责 boundary / observation / initial 点
- boundary / observation / initial 点是在 `hapinn/workflow.py::prepare_static_training_data(...)` 里一次性采样的

## 6. 如果你希望新方法能进入整套实验脚本，还要改这些地方

只改 `hapinn/samplers.py` 能让“单次训练命令”跑通，但如果你想让它进入 smoke/core suite/论文图表流程，还要补下面这些脚本。

### 6.1 smoke 和 suite

- `scripts/run_core_smoke.py`
- `scripts/run_core_suite.py`

这里维护了方法列表，比如：

- `fixed`
- `random_r`
- `rad`
- `ha`

如果你希望 `python -m hapinn core-smoke` 或 `core-suite` 自动跑到你的新方法，要把它加进去。

### 6.2 论文 sweep 脚本

- `scripts/run_figure_sweeps.py`
- `scripts/run_paper_tables.py`

这两个脚本也写死了方法列表和覆盖参数。如果你要让新采样器出现在 sweep 结果里，要同步更新。

### 6.3 画图标签和颜色

- `scripts/reproduce_paper_figures.py`

这个文件里有：

- `LABELS`
- `COLORS`

如果你希望导出的图里能显示新方法名字和颜色，也要加。

## 7. 最小可行调试路径

如果你只是想先把新采样器跑起来，不要一开始就碰整套论文脚本。最省时间的路径是：

1. 先改 `hapinn/samplers.py`
2. 再改 `hapinn/config.py` 默认值
3. 用单条命令直接试跑
4. 跑通以后再决定要不要接入 `run_core_smoke.py` / `run_core_suite.py`

推荐先用这类命令：

```bash
python3 -m hapinn train \
  --config configs/poisson_1d.yaml \
  --set train.steps=30 \
  --set train.log_every=10 \
  --set train.save_every=30 \
  --set sampler.name=my_sampler \
  --set output.root=artifacts_debug \
  --set output.method_name=my_sampler_debug
```

这样问题最小，排查最快。

## 8. 常见容易卡住的点

### 8.1 只改了 `sampler.name`，没改 `output.method_name`

结果：

- 代码可能跑了
- 但输出目录名还是旧方法名
- 你会误以为新方法没生效

### 8.2 只改了配置，没改注册表

要么漏了：

- `hapinn/samplers.py::build_sampler`
- `hapinn/problems.py::build_problem`

这种情况下运行会直接 `KeyError`。

### 8.3 以为 observation / boundary 也会跟着重采样

不会。

当前框架里动态变化的是 residual 点。
边界点、初值点、观测点默认是在训练前一次性准备好的静态数据。

### 8.4 改完单次训练能跑，但批量脚本里看不到新方法

这通常不是采样器逻辑没生效，而是实验脚本的方法列表没把你的新名字加进去。

## 9. 一句话记忆版

如果你现在要开始动手，最短路线就是：

1. 先看 `configs/*.yaml` 里的 `model` 和 `sampler`
2. 再看 `hapinn/models.py::build_system`
3. 再看 `hapinn/samplers.py::build_sampler`
4. 最后看 `hapinn/train.py` 里 `sampler.maybe_resample(...)`

如果你愿意，下一步我可以继续直接帮你把“新采样器模板”也加进代码里，留一个你只需要改核心逻辑的骨架。
