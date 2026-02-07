# 目标跟踪评估平台

集成 OTB Benchmark、ORTrack、LaSOT 三种评估工具的综合评估平台。

## 安装与运行

```bash
pip install -r requirements.txt
python app.py
```

然后在浏览器中打开 `http://localhost:5000`。

## 功能

### 数据管理
- 上传数据集序列列表、属性文件、GroundTruth、缺失标注、跟踪结果
- 所有数据保存在 `data/` 目录下，持久化存储
- 支持增量上传和替换
- 支持批量删除

### 评估方法
平台集成了以下三种评估方法的所有指标：

| 方法 | 指标 | 类型 |
|------|------|------|
| OTB | AUC | 成功率 |
| OTB | Success@0.5 | 成功率 |
| OTB | Precision@20 | 精度 |
| ORTrack | AUC | 成功率 |
| ORTrack | OP50 | 成功率 |
| ORTrack | OP75 | 成功率 |
| ORTrack | Precision@20 | 精度 |
| ORTrack | NormPrecision | 精度 |
| ORTrack | FPS | 速度 |
| LaSOT | AUC | 成功率 |
| LaSOT | Success@0.5 | 成功率 |
| LaSOT | NormPrecision@0.20 | 精度 |
| LaSOT_NONNORM | AUC | 成功率 |
| LaSOT_NONNORM | Success@0.5 | 成功率 |
| LaSOT_NONNORM | Precision@20 | 精度 |

### 可视化
- 总体成功率图 / 精度图（OTB 风格）
- 属性分析图（按属性分别绘制）
- 属性雷达图
- 逐帧 IoU 图
- 帧上跟踪框可视化
- 所有图表和表格支持下载

### 数据上传格式

1. **数据集详情**: ZIP 文件，包含若干 .txt 文件，每个 txt 文件名为数据集名，内容为视频序列名，每行一个
2. **属性文件**: ZIP 文件，包含子文件夹（数据集名），每个子文件夹内有视频序列的属性 txt 文件（0,1逗号分隔）和 att_info.txt（属性名逗号分隔）
3. **GroundTruth**: ZIP 文件，包含子文件夹（数据集名），每个子文件夹内有视频序列的 GT txt 文件
4. **缺失标注**: ZIP 文件，包含子文件夹（数据集名），每个子文件夹内有视频序列的缺失信息（每帧一行，0=正常 1=缺失）
5. **跟踪结果**: ZIP 文件，结构为：算法名/数据集名/视频序列.txt（+ *_time.txt 用于 FPS 计算）

### 注意事项

- ORTrack 对 UAV 数据集和 LaSOT 数据集有不同的异常值处理方式，请在评估时正确设置数据集类型
- LaSOT 评估会自动检测 GT 中的 [1,1,1,1] 占位符并将其标记为缺失帧
- 所有指标的计算方法严格遵循源代码实现
