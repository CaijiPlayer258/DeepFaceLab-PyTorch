# 协作约定（给未来的我 / 给 agent）

## 版本与参考源码（死规则，不要再搞错）

**我们做的是 4.0**。它是**我们自己的版本**，不是 DeepFaceLab 官方的任何版本号。

| 目录 | 是什么 | 能不能当 4.0 的参考 |
|---|---|---|
| `D:\MyProject\DeepFaceLab-PyTorch-4.1` | **当前项目**（4.0 的后续，4.1） | 就是它自己 |
| `D:\MyProject\DeepFaceLab-PyTorch` | **我们的 4.0**（`core/` + `modeling/` 那套结构） | **要对比 4.0 的实现，看这里** |
| `D:\MyProject\DeepFaceLab-PyTorch-4.1-onlyTrainer` | 4.1 的只训练裁切版 | 同 4.1 |
| `D:\MyProject\iperov-dfl` | **DFL 官方 2.0**（iperov 的原版） | **不是 4.0**。结构、命名、优化器全不一样，别拿它当 4.0 |

**踩过的坑**：找「梯度累积」的实现时，我默认 `iperov-dfl` 是 4.0 去翻它，
方向从一开始就错了。用户已经强调过多次：**iperov 是官方 2.0**。

规矩：
- 说「4.0」= 我们的版本，参考源码是 `D:\MyProject\DeepFaceLab-PyTorch`。
- 说「官方」「原版」「2.0」= `iperov-dfl`。
- 不确定某个目录是什么时，**先看它的目录结构**（有没有 `app/engine` / `core` / `modeling`）
  和 README 首行，别凭名字猜。
- 移植/重写某个功能前，先确认「4.0 里这个功能在哪、怎么写的」，再去 4.1 里找对应位置。

## 提交与推送

- **改动一律先提交到本地。** 不要自动 push。
- **push 必须等用户明确确认**（「推吧」「可以推了」这类）。没说要推就不推。
- 推送走 **Watt Toolkit（Steam++）** 的本地代理：
  `git -c http.proxy=http://127.0.0.1:26561 push ...`
  代理没在监听时，先启动 `C:\Program Files\Steam++\Steam++.exe`，等十几秒再试。
- 需要整理历史时（多个小提交压成一个）：`git reset --soft <base>` + 一次提交 +
  `push --force-with-lease`。这是重写历史，只能在用户认可后做。

## 提交粒度

- 一件事一个提交，**验证过再提交**；过程性的小修不要单独落提交，攒到这件事结束。
- 提交信息用中文，写「做了什么」也写「为什么」，结构性/行为性改动要带验收方式。
- 标题里不要假装完成：没验完的写「进行中」。

## 验证

- 后端改动：`python app/tools/accept/trainer_accept.py` / `python app/tools/accept/merge_accept.py`（会起后端 + 无头 Edge）。
- 界面改动：至少跑一次 i18n 审计 `python app/tools/audit/i18n_audit.py`，中文没进词典会以退出码 2 报警。

## 前端页面规则（务必遵守）

新增任何**页面**（尤其是「模块 → 运行视图」这种二级页）时，必须同时登记下面四张表，
少登记一张就会出现「切走再切回来，回到错误的页」或「侧栏不高亮」——这是复发性老 bug：

| 表 | 作用 | 漏了会怎样 |
|---|---|---|
| `PAGE_IDS` | key → 页面 DOM id | 页面打不开 |
| `PAGE_GROUP` | 子页 → 所属模块分组 | 侧栏回不到该子页 |
| `NAV_ALIAS` | 子页 → 高亮的侧栏项 | 侧栏不高亮 |
| `SUB_PARENT` | 子页 → 父模块（用于子页记忆） | 从别的页面切回来时丢掉当前视图 |

反面例子（已修）：`extract-run`（提取运行视图）最初只加了 `PAGE_IDS`，
切换页面再回来就回到参数页；`run` / `train-cfg` 当年也是同一个坑。

**任务结束后**要清理记忆，否则下次点模块还停在空的运行视图：

```js
delete SUB_MEMORY["extract"];
if (LAST_PAGE["extract"] === "extract-run") LAST_PAGE["extract"] = "extract";
```

## CSS 规则

- 注释必须闭合。`/*` 少写一个 `*/` 会把**文件后半部分全部吞掉**，
  表现是"某些样式突然不生效"，而且很难查（曾吞掉 1200 行，含合成器整段样式）。
  改完 CSS 用脚本核对 `/*` 与 `*/` 数量或做线性扫描。
- 覆盖 `.btn` 的颜色必须带 `!important`（`.btn` 自身用了 `!important` 的近黑底）。

## 数据安全铁律

**永远不提供「直接删除」选项。** 所有批量清理/过滤/去重操作只能把文件**移动到 `_trash`**，
并保留 `/api/dataset/restore` 撤销能力。数据无价，用户手滑一次就没了。

- 后端：`/api/dataset/apply` 只实现 rename 到 `_trash`，**不实现** `unlink`/`rmtree` 分支；
- 前端：参数表里不允许出现「处理方式 / 直接删除」这类选项（曾存在但从未接线，纯误导）；
- 真要腾空间，由用户自己去资源管理器删 `_trash`。
