# 双臂双手钢琴强化学习

可运行的 **MuJoCo + Gymnasium + PyTorch + PPO** 原型：用参考运动规划和一个联合残差策略，协调左右两只手弹白键、黑键、和弦与重复音。输入已有曲谱，输出受限的位置目标。

当前没有确定机械臂、灵巧手型号，因此模型采用 **两个三轴笛卡尔手腕 + 每手五个三轴指尖**，共 36 个驱动量；琴键具有真实接触、弹簧、阻尼与行程。它用于验证算法闭环，并非某个型号机器人的数字孪生，也不含真机通信或控制代码。重力设为零，代表理想重力补偿的简化装置。

## 安装与演示

需要 Python 3.11+ 和 [uv](https://docs.astral.sh/uv/)。默认安装 CPU 版 PyTorch，不要求 GPU。所有命令在本项目目录执行。

```bash
uv sync --group dev
uv run piano-rl demo --score examples/mixed_chords.json --output runs/demo
```

用浏览器打开 `runs/demo/reference/replay.html`，可播放、拖动和调速查看两只手实际运动、黑白键高度、目标音符与真实键程。原始状态与触键事件在同目录的 `episode.json`；指标在 `runs/demo/evaluation.json`。回放为离线 HTML，无 CDN 或网络依赖。

**demo 是规划器的零残差参考控制，不代表训练后的表现。** 它用于先检查曲谱、接触和评分是否正确。

## 训练与评估

先执行短训练验证整个链路：

```bash
uv run piano-rl train --timesteps 512 --envs 1 --rollout-steps 64 --batch-size 32 --epochs 2 --output runs/smoke
uv run piano-rl evaluate --model runs/smoke/model.zip --score examples/mixed_chords.json --episodes 3 --output runs/eval
```

短训练只证明采样、PPO 更新、保存和加载可用，不证明策略已收敛或优于参考控制。正式训练可从下面的课程开始；训练步数是实验预算，不是性能保证：

```bash
uv run piano-rl train --stage single --timesteps 100000 --output runs/single
uv run piano-rl train --stage melody --resume runs/single/model.zip --timesteps 200000 --output runs/melody
uv run piano-rl train --stage chords --resume runs/melody/model.zip --timesteps 200000 --output runs/chords
uv run piano-rl train --stage mixed --resume runs/chords/model.zip --timesteps 300000 --output runs/mixed
uv run piano-rl evaluate --model runs/mixed/model.zip --stage mixed --randomize --episodes 20 --output runs/validation
```

- `single`：混合黑白键的单指与重复音；`melody`：单手短旋律；`chords`：单手和弦；`mixed`：双手黑白键和弦。
- 每轮生成练习，改变音高或力度；固定曲谱可用 `--score path.json` 或 `--score path.mid`。这些课程是有限的练习分布，不能代表任意曲目泛化能力。
- `--envs` 使用多个独立 MuJoCo 环境顺序采样；当前为 CPU `DummyVecEnv`，不宣称 GPU 并行物理仿真。
- 训练启用琴位、按键刚度/阻尼、摩擦、驱动增益、观测噪声及 0–2 个控制步延迟随机化。
- 输出 `model.zip`、`config.json`、Monitor 日志和每一万采样步附近的 checkpoint。训练结束会用独立种子，分别评估参考控制和 PPO 策略。
- `--resume` 延续模型和优化器；PPO 的 rollout、batch、epoch 设置继承 checkpoint，新参数中的同名设置不覆盖它们。环境数量、课程和新采样预算可以改变。
- `evaluate` 对两种控制使用相同曲谱和种子，分别输出 `reference/`、`policy/` 回放与逐轮指标。`--randomize` 可测随机化扰动下的表现。默认评估不加扰动。

## 模型与控制

```text
4 帧机器人状态 → MLP(256,256) → GRU(128) ──────────┐
未来 2 秒音符 → Linear(128) → Transformer(2 层,4 头) ├→ 融合 MLP(512,256)
                                                  ├→ Actor MLP(256) → 36 维高斯动作
                                                  └→ Critic MLP(256) → 状态价值

曲谱 → 左右手/指法规则 → 指尖参考轨迹 → 参考位置 + 有界残差
     → 位置/速度限制 → PD 位置执行器 → MuJoCo 接触 → 琴键事件和奖励
```

Actor 和 Critic 使用同样结构、参数独立的观测编码器与输出网络，避免价值损失直接改变 Actor 的特征。Actor 动作头采用小增益正交初始化，使初始平均残差接近零。左右手同属一个 Actor、共同获得全部状态和曲谱信息。GRU 每次编码最近 4 帧（80 ms），不是跨 PPO rollout 保存隐状态的 recurrent PPO；这种短历史形式可直接使用 SB3 PPO。

| 输入/输出 | 形状与语义 |
| --- | --- |
| `state` | `4 × 361`：归一化驱动位置/速度、指尖位置、接触力、88 键位移/速度、上次动作、参考位置误差、进度 |
| `score` | `32 × 12`：音高、按下/释放相对时间、力度、手、指、琴键 XYZ/宽度/键程、有效标记 |
| 动作 | `36`：左手腕 XYZ + 左手五指 XYZ，再接同样的右手顺序；索引 0–4 按键盘从左到右排列，并非人体拇指命名 |
| 残差幅度 | 手腕最大 10/10/8 mm，指尖每轴 4 mm；控制 50 Hz，物理 500 Hz |

曲谱 token 按时间排序，最多保留 32 个；超出窗口容量的远期音符暂时不可见。没有音符时使用空 mask 的显式处理，避免 attention 产生 NaN。

88 键覆盖 A0–C8。白键宽约 23.5 mm，黑键更窄、表面高 12 mm，触键点更靠后；白/黑键行程分别为 10/8 mm。参考轨迹在换键时先抬起，按力度改变下压时长。位置与速度限制作用于最终参考加残差；指尖相撞或接触力超过阈值会终止本轮。这些限制属于仿真原型，不等价于真机安全控制器。

## 曲谱格式与边界

```json
{
  "notes": [
    {"pitch": 48, "start": 0.0, "duration": 0.4, "velocity": 80, "hand": "left", "finger": 2},
    {"pitch": 61, "start": 0.0, "duration": 0.4, "velocity": 85, "hand": "right", "finger": 2}
  ]
}
```

时间单位为秒；`pitch` 为 MIDI 21–108，`velocity` 为整数 1–127。`hand`、`finger` 可省略，默认以 MIDI 60 分配左右手，再按可用手指和琴键位置分配。相同 `start` 表示同时弹奏。环境统一添加 0.6 秒预备时间，回放中的时间包含它。

原型要求每音至少 0.10 秒，相同音高重复之间至少有 0.10 秒释放间隔；同手超过五指、指定手指占用冲突、超出简化手跨度会报错。规则不求解高级指法、交叉手、踏板或任意复杂曲谱。MIDI 支持同步的 type 0/1、tempo 变化、以零力度 note_on 表示 note_off；忽略鼓通道，明确拒绝踏板按下、未闭合音符及相同通道同音重叠。

## 奖励与实际指标

琴键压下超过 65% 产生 note_on，回弹到 20% 以下才重新允许触发。持续按住同一个键不会重复得分；规划器不能直接发出“成功”事件。

- 触键匹配允许目标起音前后 120 ms，按音高一对一匹配，奖励正确起音、释放时序和力度近似值，惩罚误触与漏音。
- 黑白键和弦成功要求组内所有音符都匹配，实际起音最大间隔不超过 80 ms。
- 额外奖励包括目标键覆盖、参考跟踪；惩罚非目标键深度、动作幅度/变化、过大接触力及碰撞。
- 评估报告准确率、召回率、F1、黑/白键分别召回率、和弦同步成功率、起音/释放误差、释放召回率以及失败率。
- `velocity_mae_proxy` 使用触发时键速作为力度近似，**未校准为真实钢琴 MIDI velocity**。它不是声学音量或持续按压力。

## 验证

```bash
uv run pytest -q
uv run python -m compileall -q src
uv build
```

测试覆盖 MIDI 时序、指法冲突、重复音判定、黑白键和弦同步、真实物理参考演奏、Gymnasium 接口、随机种子与空曲谱网络梯度。离线回放不依赖 OpenGL；`PianoEnv(render_mode="rgb_array")` 可选用 MuJoCo 渲染器，需要可用的 OpenGL/EGL 驱动。

本次验证：21 项测试通过，wheel/sdist 构建通过；以 seed 7、单环境、64 步 rollout、32 batch、2 epochs 完成 2048 步 PPO 训练，并从磁盘重新加载模型。示例曲谱中的 15 个音符、3 组黑白键和弦全部匹配，零误触；seed 10007–10009 的三个随机化评估回合也通过相同音符/和弦指标。这只是小样本功能验证，参考控制同样可以完成这些练习，不构成 PPO 优于规划器或已泛化到新曲目的证据。

## 接入真实机器人前

确定机械臂/手型号后，应以真实 URDF/MJCF、独立驱动量与耦合关系替换 `physics.py` 的笛卡尔结构，用 FK/IK 和真实控制周期重建参考与动作映射，并重新训练。还需标定键盘坐标、键程、实际 MIDI/触觉观测及控制延迟，验证关节/力矩/碰撞限制。这一阶段尚未实现；当前 checkpoint 不可直接发送给真机。

代码入口：`score.py`（曲谱/指法）、`planner.py`（参考轨迹）、`physics.py`（物理模型）、`env.py`/`events.py`（环境/评分）、`policy.py`（网络）、`cli.py`（训练/评估）。
