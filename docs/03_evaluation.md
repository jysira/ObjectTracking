# 第三阶段：评估、比较和优化

目标：用独立人工真值验证系统，而非把模型自己的输出当答案。

## 先做越线事件评估

复制 `examples/events_gt.csv` 表头，逐帧观看原视频，把真实越线写进去。例子仅说明格式，不要直接当成自己视频的真值：

```csv
frame,time,id,type,direction,duration
151,5.0,1,cross,-1_to_1,
241,8.0,2,cross,1_to_-1,
```

30 FPS 下第 151 帧时间为 5 秒。这里的人工 id 仅作记录；事件匹配根据方向和时间，不要求预测 ID 与人工 ID 相同。脚本通过一对一分配，先最大化容差内同方向匹配数量，再减小时间误差。输出 TP、FP、FN、precision、recall、时间误差及未匹配事件。无预测时 precision 为 null，无真值时 recall 为 null。

方向判错会形成一个漏事件和一个多余事件。人工复核 `missed` 与 `false_events`，区分方向错误、重复计数和漏计。密集同时过线时仅凭方向和时间无法可靠区分每个人，应人工复核匹配，或扩展加入人工身份映射。

## 再做身份评估

为一小段单类别人员视频逐帧标注框和一致的真实 ID，推荐用支持视频插值标注的工具。导出 MOTChallenge 格式，frame 和 id 从 1 开始，坐标为像素：

```text
1,1,100,50,40,120,1,-1,-1,-1
2,1,102,50,40,120,1,-1,-1,-1
```

第 7 列真值 confidence 设为 1；每一帧所有需要评估的人员都必须标注，不能只写上述两行就评估整段视频。预测结果已自动输出为 mot.txt。类别、有效帧段、遮挡标注口径须与真值一致。该脚本适用于自建单类、完整标注数据，不包含 MOTChallenge 官方的干扰物/忽略区域处理，不应作为官方榜单成绩。

`motmetrics` 输出 IDF1（综合身份准确性）、IDP、IDR、MOTA、MOTP、ID switches、漏检和误检。IDF1/MOTA 是比例；MOTA 可能为负；本实现 MOTP 是匹配框的平均 IoU 距离，越低越好。没有实现 HOTA，需要时接入 TrackEval，不能用其他指标替代名称。

## 比较顺序

1. 固定视频、模型、imgsz、conf、NMS IoU，只换 ByteTrack/BoT-SORT。
2. 记录 Ultralytics 版本与实际跟踪 YAML。查看已安装版本的 botsort.yaml 的 `with_reid`，默认对比不宣称使用外观 ReID。ReID 的模型和开销需要单独记录。
3. 一次只改一个参数。先看检测漏检，再看关联，再看事件逻辑。检测框没有出现时，单改计数线解决不了问题。
4. imgsz 从 640 升到 960 可改善某些小目标，但通常更慢；先做同视频对比。关联阈值和 track_buffer 通过复制已安装跟踪 YAML 后配置；当前 CLI 只接受两个标准 YAML，进阶时可自行扩展为路径参数。
5. 调参结束后在留出的测试视频上统一评估，报告各视频结果，避免只展示最好的一段。

## 建议记录表

| 方案 | 测试视频 | IDF1 | ID switches | 事件 precision | 事件 recall | 端到端 FPS |
| --- | --- | --- | --- | --- | --- | --- |
| YOLO26n + ByteTrack | 4.mp4 (90 s) | 76.65% | 8 | 100.00% | 100.00% | 28.78 |
| YOLO26n + BoT-SORT | 4.mp4 (90 s) | 74.21% | 10 | 100.00% | 100.00% | 18.64 |

> MOT uses 13,489 annotated boxes for five people across seven shots. Ground-truth IDs restart at each cut. Inference outputs and FPS are from the original runs.

- ByteTrack: MOTA 96.03%, 130 missed boxes, 398 false positives. BoT-SORT: MOTA 95.29%, 179 missed boxes, 446 false positives. ByteTrack was about 54% faster and had a 2.44 percentage point IDF1 advantage.
- Both trackers matched all six labeled crossings within the 0.5 s tolerance. Mean absolute timing error was 0.261 s for both. This result covers the six labeled events in this video.
- The previous run used IDs shared across cuts. The current MOT scores reflect the updated ground truth and are comparable between the two tracker rows.



不要提前设定某个分数就算所有场景合格。实习项目更看重评测口径清晰、对比公平、失败原因解释准确。

## 面试前必须能解释

- 检测和跟踪有什么区别，IoU 为什么能用于关联？
- Kalman Filter 的预测/更新如何帮助短暂遮挡？
- ByteTrack 为什么使用低分框？误检与漏检的权衡是什么？
- ID 切换为什么会影响越线统计？IDF1 与检测 mAP 有什么区别？
- FPS 测量包含哪些操作？调大输入分辨率有什么代价？
- 举一个失败案例：证据是什么，改了什么，测试是否改善？

实习后再深入 ReID 训练、相机运动补偿、多摄像头跟踪、HOTA、人体姿态与时序动作识别，以及 ONNX/TensorRT 部署。
