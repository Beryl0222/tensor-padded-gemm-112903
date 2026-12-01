# 门控投影权重页

相邻两层对中间特征使用不同的物理切片方式，诊断端保留一组原始隐藏语义。

`inputs/exchange.json` 是可离线使用的合成交换包，字段及单位见 [交换格式](交换格式.md)。解析交换包不需要设备、模型权重或额外数据。依赖使用 Python 3.11 与 NumPy 2.2.6。

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

已准备的测试检查交换包内容及 NumPy 对这些输入的解读。

## 可嵌入的分块双层投影

`gemm_pages` 把交换包变成一套可直接跑在 CPU 上的实现，`inputs/` 之外不需要设备：

```python
import gemm_pages as gp

result = gp.run("inputs/exchange.json", "joined")
result.reads              # 真实物理页读取次数
result.peak_cells         # 工作区峰值（活跃数值 + 索引 + 页缓冲）
result.codes("primary")   # 生产码，按输入行
result.codes("trace0")    # 诊断码，按 (行, 列)
```

- **逻辑列 vs 物理页**：`Bundle.needed_columns` 只看该消费对象真正需要的列；生产忽略第二层权重恰为零的列，诊断按自己声明
  的列读取。列只要缺一个输入段就不可用，`Bundle.missing_surfaces` 会指名是哪个组、哪一段、哪一页。
- **同一份加偏置隐藏值、两个读口**：`Runtime.hidden_tile` 先加 `b` 再按输入段累加，得到门控前的 `h`；生产走
  `h·logistic(h)`，诊断读 `h` 本身（`gemm_pages.ports`）。诊断码只用于诊断，不会回灌生产值。
- **码格式与误差**：生产用 `output_scale` 的有符号 16 位码，诊断各用自己的 `encoding`/`scale`；都是最近偶数舍入后饱和，
  每个被请求的值分别满足其消费角色的绝对误差（`Delivery.within_tolerance`）。
- **工作区分块**：`Runtime` 一次只保留一行的隐藏块和一个页缓冲；页缓冲可被换出后从原包回读，峰值记的是实测的
  `tile + 页缓冲`，从不铺开整个隐藏张量（`limits.large_shape` 远超 `scratch_cells`）。
- **按排序交付**：`Planner` 按 `(-priority, id)` 处理，高优先的可行订阅先保证；低优先诊断不能挤占高优先生产的读取
  （`limits.diagnostic_extra_reads`，与生产共用的页不计额外读取）。可行性按**组合**判断：会试多种执行顺序，
  某一种顺序的换页或超限不会把整个组合判死（`Planner.execute`）。
- **换页维修**：`versions` 里换掉第二层页后，原本不读的隐藏列变成必需。`gemm_pages.shortfalls` / `repair_view`
  指出哪一个订阅缺哪一个输入段；`Ledger` 让未受影响的旧交付（诊断）按原证据继续复用，只有新工作才重新取页。
- **重跑**：`Bundle.variant(x=…, padding_width=…, subscriptions=…, versions=…, limits=…)` 改写输入行、装填槽宽、
  订阅或预算后重新规划，拿到实测耗用和各订阅可解码的结果。
