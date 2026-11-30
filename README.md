# 三维曲面局部塑形工具（Local Surface Sculpting Toolkit）

对真实三角网格表面做局部顶点塑形：鼠标/笔射线命中表面后，按声明的**世界空间
半径、压力、衰减**计算顶点位移。提供两种有明确几何语义的笔刷，并正确处理
薄壳、折叠面、窄缝、断开部件与不同网格密度。位移是真实几何修改，可保存为
网格文件，并可从笔划记录做确定性重放。

## 启动方式

```bash
pip install -r requirements.txt

# 交互式雕刻画布（默认打开内置“薄壳 + 耳片”测试场景）
python -m sculpt.gui

# 打开自己的网格（ply/stl/obj/glb 等 trimesh 可读格式）
python -m sculpt.gui path/to/mesh.ply
```

需要桌面图形环境（OpenGL）。无显示的服务器可用命令行驱动做无头雕刻与验证：

```bash
# 内置场景：雕刻 -> 保存网格与笔划 -> 在全新网格上重放并校验
python -m sculpt.cli demo --scene ear   --outdir ./out
python -m sculpt.cli demo --scene slit  --outdir ./out
python -m sculpt.cli demo --scene sphere --outdir ./out

# 对任意网格应用已保存的笔划
python -m sculpt.cli sculpt mesh.ply --strokes out/ear-strokes.json --mesh-out carved.ply
python -m sculpt.cli replay mesh.ply --strokes out/ear-strokes.json --verify
```

## 图形入口（雕刻编辑画布）

塑形笔刷的主入口是图形画布，命令行仅用于无头构建与校验：

| 图形控件 | 真实行为 |
| --- | --- |
| 左键拖动 | 沿真实表面雕刻，每次印记由内核移动实际顶点 |
| Radius 滑杆 | 直接写入内核 `BrushParams.radius`（世界单位），拖动即改作用半径 |
| Strength 滑杆 | 直接写入 `BrushParams.strength`（单印记最大位移） |
| Orange 复选框 | 叠加每个顶点的真实位移标量场（变形前后顶点之差） |
| **Load pack 按钮** | 载入 `assets/stroke_pack` 中的素材：换上素材网格，用真实内核重放其笔划 JSON，预览区显示的是重放产生的顶点位移与表面，不是预制数据 |
| Replay / Save 按钮 | 校验重放、保存真实网格与笔划 |

Load pack 调用的是 `SculptCanvas.action_load_pack` → `SculptKernel.replay`，
未认领的扫描素材会被门禁拒绝并在状态栏报错。无显示环境下该动作的无渲染逻辑由
`tests/test_gui.py` 覆盖。

## 画布操作

| 操作 | 行为 |
| --- | --- |
| 左键拖动 | 沿真实表面雕刻（每次移动产生一个笔刷印记） |
| 右键 / 中键拖动 | VTK 默认轨道旋转 / 平移 |
| `u` / `r` 键 | 撤销 / 重做 |
| Radius 滑杆 | 声明的**世界单位**半径（视图缩放不改变它） |
| Strength 滑杆 | 单印记最大位移量（世界单位） |
| Blue 复选框 | 开=推拉笔刷，关=平滑笔刷 |
| Green/Red 复选框 | 推（沿法线向外）/ 拉（沿法线向内） |
| Purple/Grey 复选框 | 测地邻域 / 欧氏邻域 |
| Orange 复选框 | 叠加显示每个顶点的位移量标量场 |
| Undo/Redo/Save mesh/Save strokes/Replay | 几何撤销重做、真实网格保存、笔划保存与校验重放 |

黄色圆环按世界半径生成并贴合命中表面法线；缩放视图只改变它的屏幕大小，
不改变世界覆盖范围。状态栏显示每次印记移动的顶点数、位移范数与失败原因，
错误回传到塑形笔刷而不是崩溃。压感笔在支持的 VTK 构建上读取真实压力，
不支持时压力回退为 1.0。

## 两种笔刷的几何语义

- **推拉（pull_push）**：命中点邻域内每个顶点沿其**面积加权顶点法线**
  平移 `sign * strength * pressure * falloff(d)`，`d` 为到命中点的距离，
  `falloff` 为 smoothstep（默认）或 linear，边缘衰减到 0。
- **平滑（smooth）**：显式拉普拉斯松弛，顶点向其边长加权的邻域质心移动
  `strength * pressure * falloff(d)`，降低局部曲率而不做任何表面着色。

## 命中与邻域选择（薄壳/折叠/断开部件）

每个印记执行同一条选择流水线（见 `sculpt/kernel.py`）：

1. 对真实表面射线求交，得到命中面片、命中点与插值法线；
2. 只保留命中面片所属**连通分量**的顶点——邻近但不连通的部件不会被一起塑形；
3. 邻域二选一：
   - **测地（默认）**：在边图上做多源 Dijkstra，沿表面走，不会穿过薄壳或窄缝；
   - **欧氏**：以命中点为球心的直线球，会跨过窄缝，但仍受下面两步约束；
4. **背面剔除**：顶点法线与命中法线夹角超过阈值（默认 90°）即剔除，
   因此屏幕圆覆盖到的薄壳背面顶点不会被拖动。

这保证“屏幕圆覆盖到的所有背面顶点都被选中”的做法不会发生；薄壳两侧、
折叠面两侧、邻近但不连通的部件被正确区分。

## 确定性与法线更新

一个印记内，先基于**印记前的同一份法线场**算出全部顶点位移，再一次性批量
提交；顶点索引顺序不影响结果，连续输入不会因局部法线更新先后而产生随机
偏转。相同射线序列产生逐位一致的几何（测试 `test_identical_inputs_give_identical_outputs`）。
法线在几何提交后统一重算，方向与位移、空间尺度一致。

## 笔划记录、重放与撤销

- 每个印记记录射线原点/方向、压力、受影响顶点集与位移范数（`sculpt/stroke.py`），
  保存为 JSON；
- 重放在全新网格上重放全部射线与参数，默认校验受影响集合与位移范数完全一致，
  不一致即报错（不是静默成功）；
- 撤销/重做保存真实顶点数组快照，撤销恢复的是实际几何而非视觉状态。

## 保存的产物

- `*.ply`（也支持 stl/obj/glb）：真实位移后的网格，不是顶点涂色，也不替换
  预制模型；
- `*-strokes.json`：完整笔划，可在任意同拓扑网格上重放。每个印记额外保存
  采样时刻 `t` 与当时的世界半径 `radius`（旧版没有这两个字段时按缺省读取）。

## 可重放笔划素材包（assets/stroke_pack）

随仓库提供一个**真实存在、可被初版内核直接加载**的笔划素材包，覆盖刻线
（incise）、隆起（raise）、边缘修整（edge_dress）三类造型用途：

```bash
# 从程序化基础曲面重新生成全部素材（基础曲面与轨迹均自行生成）
python -m sculpt.cli pack build  --outdir assets/stroke_pack
# 校验作用区位移、重放一致性、串面与背面保护
python -m sculpt.cli pack verify --pack assets/stroke_pack
# 仅扫描点版本：制作者认领连接后才发布判据
python -m sculpt.cli pack claim  --pack assets/stroke_pack --pairs 0,12 12,47 --operator maker@studio
python -m sculpt.cli pack list   --pack assets/stroke_pack
```

每个素材目录包含：源网格 PLY、内核可直接加载的 `-strokes.json`、变形前后
顶点集（`*-base/sculpted-vertices.npy`）、参考顶点集合与两种点标
（`*-reference-sets.json`）、效果图 `*.png`；清单 `manifest.json` 保存每个素材的
来源（构建器、参数、是否保留拓扑）与构建期执行证据，`validation-report.json`
是独立重跑校验得到的证据，`hinge-perturbation.json` 是小幅移动铰链后的重放对照。

### 双层雕刻练习件与两种点标方案的选定

`hinge_practice_piece` 在同一外廓内做两对挨得极近的薄片：

- **铰链对（hinged）**：上下两层在 x=0 端用共享三角端盖真正焊接，是一个连通
  分量；测地笔划沿表面绕经铰链从上层走到下层，两层都被合法塑形；
- **接触对（contact）**：两个独立封闭薄壳，间距极小但**从未焊接**，是两个连通
  分量；上层笔划在测地/欧氏两种邻域下都不可能触及下层。

素材构建时对同一命中点序列同时生成两套真值并写入清单的
`labeling_policy`：

1. **测地邻域真值（geodesic，选定方案）**：在边图上按测地距离生成参考笔域，
   能表达经铰链连通的路径，与内核选择流水线同构；
2. **薄壳两层独立点标（shell）**：上下层各自在直线球内独立打标、层间无图。
   它在单层件上与测地真值一致，但无法表达焊接铰链路径，且吞噬半径下会把
   未连通的下层标为“球内点”——因此只作为对照，发布判据采用测地真值。

### 扫描点源的认领门禁

`topology_preserved_source` 保留完整面片，直接按测地距离发布参考笔域；
`scan_points_source` 只有带噪声的点、没有面片与边图，其素材以
`release_status="unclaimed"` 写入，**所有发布判据暂缺**，加载判据会抛
`PermissionError`；只有操作者通过 `pack claim`（或 `claim_scan_connections`）
认领连接表后才转为 `released`。

### 校验与“不允许伪报”

`sculpt/validate.py` 的每项检查都在真实几何上重新执行内核，而不是读取构建期
写下的数字：`replay_consistency`（全新拓扑上重放 JSON，逐顶点比对，容差 1e-9）、
`displacement_bounds`（作用区位移不得超出强度包络且与申报值一致）、
`no_face_stringing`（实际移动集合必须等于参考集合，禁止串到未连通面/背面）、
`backface_protection`（把邻域换成吞噬整个网格的欧氏球后，背面顶点仍不得进入
印记的受影响集合；铰链件改为逐印记的上下层隔离审核）。任一不过即抛错，素材
无法自我宣称成功。

## 测试

```bash
python -m pytest tests/ -q
```

`tests/test_sculpt.py` 覆盖内核全部关键不变量：薄耳片背面隔离、
窄缝测地/欧氏差异、断开部件隔离、世界半径与密度无关性、推拉/平滑语义、
撤销重做、确定性、重放校验、网格持久化与未触及区域保持不变。
`tests/test_gui.py` 覆盖画布的无显示逻辑（环几何、法线对齐、参数校验与
错误回传、保存/重放动作、素材包真实加载与认领门禁）；依赖 OpenGL 上下文的
渲染测试在无显示/EGL/OSMesa 的环境中自动跳过。
`tests/test_stroke_pack.py` 覆盖素材包：铰链/接触拓扑、测地与壳层点标对照、
变压轨迹的压力/半径/采样时刻、扫描认领门禁、位移包络、重放一致性、串面与
背面保护、铰链扰动重放及效果图产物。

## 代码结构

```
sculpt/
  mesh.py         网格数据：邻接、连通分量、面积加权法线、射线求交、IO
  brush.py        笔刷声明：世界半径、强度、压力、衰减、邻域、背面阈值
  kernel.py       塑形内核：选择流水线、两种笔刷、撤销重做、确定性重放
  stroke.py       笔划/印记记录与 JSON 序列化（含采样时刻与半径）
  test_meshes.py  薄壳耳片、窄缝、铰链/接触双层件、尖角曲面、扫描点源等
  strokepack.py   测地轨迹、两种点标对照、素材构建/加载/认领门禁
  validate.py     位移范围、重放一致性、串面与背面保护的执行证据
  build_pack.py   程序化基础曲面 + 变压轨迹 -> 完整素材包重建脚本
  render.py       matplotlib(Agg) 离屏效果图，无需 OpenGL
  gui.py          PyVista/VTK 雕刻画布（含 Load pack 图形入口）
  cli.py          无头演示、笔划应用/校验、素材包 build/verify/claim/list
assets/stroke_pack/  随仓库交付的可重放笔划素材包与校验证据
```
