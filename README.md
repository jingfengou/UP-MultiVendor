# UP-MultiVendor

UP-MultiVendor 是基于 [United Perception（UP）](https://github.com/ModelTC/United-Perception) 实现的多平台通用感知任务框架，支持图像分类和目标检测的训练与推理。框架将显卡平台、数据、模型和任务目标解耦，通过 YAML 配置进行组合。

![YAML 配置示例：选择沐曦 C500、COCO 2017、YOLOX-S 和目标检测，构建 BaseRunner](docs/platform/images/up-framework.png)

[新机器快速开始](#quickstart) · [数据与权重](docs/platform/DATA.md) · [各层接口与输入输出](docs/FRAMEWORK.md) · [中文使用指南](https://jingfengou.github.io/UP-MultiVendor/)

## 适配结果

UP 通过 [BaseRunner](up/runner/base_runner.py) 训练 [ResNet50](configs/cls/resnet/res50.yaml)、[YOLO26s](configs/det/yolo26/yolo26s.yaml) 和 [DETR-R50](configs/det/detr/detr_r50.yaml)。强化学习任务用 [PPO](#ppo-搜索-pap-参数) 为 Faster R-CNN R50-FPN 选择 PAP 损失参数，每个候选检测器也由 BaseRunner 训练。

<a name="训练与推理性能"></a>

### 训练结果

前三个模型的平均 Loss 取自 1,200 次参数更新中的最后 500 次，末轮精度来自另一次完整训练。PAP 的平均 Reward 衡量搜索过程，耗时和 MFU 对应单个候选的四卡训练。

<table>
  <thead>
    <tr><th rowspan="2">模型</th><th rowspan="2">指标</th><th rowspan="2">NVIDIA 源码</th><th colspan="2">沐曦 C500</th><th colspan="2">寒武纪 MLU590</th></tr>
    <tr><th>实测值</th><th>对比值</th><th>实测值</th><th>对比值</th></tr>
  </thead>
  <tbody>
    <tr>
      <th align="center" scope="rowgroup" rowspan="4" valign="middle">ResNet50</th>
      <td align="left">平均 Loss</td><td align="right">6.90234 (A100)</td>
      <td align="right">6.58486</td><td align="right">平均误差 4.600%</td>
      <td align="right">6.64097</td><td align="right">平均误差 3.787%</td>
    </tr>
    <tr>
      <td align="left">末轮 Top-1</td><td align="right">75.592% (A800)</td>
      <td align="right">75.774%</td><td align="right">误差 0.241%</td>
      <td align="right">74.736%</td><td align="right">误差 1.132%</td>
    </tr>
    <tr>
      <td align="left">单步耗时 (ms)</td><td align="right">165.935 (A100)</td>
      <td align="right">118.269</td><td align="right">等效效率 182.394%</td>
      <td align="right">62.757</td><td align="right">等效效率 294.628%</td>
    </tr>
    <tr>
      <td align="left">训练 MFU</td><td align="right">3.004% (A100)</td>
      <td align="right">5.479%</td><td align="right">对齐比 182.394%</td>
      <td align="right">8.850%</td><td align="right">对齐比 294.628%</td>
    </tr>
    <tr>
      <th align="center" scope="rowgroup" rowspan="4" valign="middle">YOLO26s</th>
      <td align="left">平均 Loss</td><td align="right">3.60692 (A100)</td>
      <td align="right">3.59499</td><td align="right">平均误差 3.072%</td>
      <td align="right">3.60796</td><td align="right">平均误差 0.207%</td>
    </tr>
    <tr>
      <td align="left">末轮 mAP50–95</td><td align="right">47.2790 (A100)</td>
      <td align="right">47.2590</td><td align="right">误差 0.042%</td>
      <td align="right">47.3920</td><td align="right">误差 0.239%</td>
    </tr>
    <tr>
      <td align="left">单步耗时 (ms)</td><td align="right">464.775 (A100)</td>
      <td align="right">246.056</td><td align="right">等效效率 245.556%</td>
      <td align="right">252.765</td><td align="right">等效效率 204.890%</td>
    </tr>
    <tr>
      <td align="left">训练 MFU</td><td align="right">1.485% (A100)</td>
      <td align="right">3.647%</td><td align="right">对齐比 245.556%</td>
      <td align="right">3.043%</td><td align="right">对齐比 204.890%</td>
    </tr>
    <tr>
      <th align="center" scope="rowgroup" rowspan="4" valign="middle">DETR-R50</th>
      <td align="left">平均 Loss</td><td align="right">26.58919 (A100)</td>
      <td align="right">26.55475</td><td align="right">平均误差 1.472%</td>
      <td align="right">26.56202</td><td align="right">平均误差 1.450%</td>
    </tr>
    <tr>
      <td align="left">末轮 bbox AP</td><td align="right">39.8194 (A800)</td>
      <td align="right">39.3648</td><td align="right">误差 1.142%</td>
      <td align="right">39.1929</td><td align="right">误差 1.573%</td>
    </tr>
    <tr>
      <td align="left">单步耗时 (ms)</td><td align="right">341.248 (A100)</td>
      <td align="right">254.982</td><td align="right">等效效率 173.982%</td>
      <td align="right">220.845</td><td align="right">等效效率 172.179%</td>
    </tr>
    <tr>
      <td align="left">训练 MFU</td><td align="right">3.725% (A100)</td>
      <td align="right">6.480%</td><td align="right">对齐比 173.982%</td>
      <td align="right">6.413%</td><td align="right">对齐比 172.179%</td>
    </tr>
    <tr>
      <th align="center" scope="rowgroup" rowspan="3" valign="middle">PAP</th>
      <td align="left">平均 Reward</td><td align="right">0.168525 (A100)</td>
      <td align="right">0.167775</td><td align="right">平均误差 1.818%</td>
      <td align="right">0.159850</td><td align="right">平均误差 5.148%</td>
    </tr>
    <tr>
      <td align="left">单步耗时 (ms)</td><td align="right">581.995 (A100)</td>
      <td align="right">420.068</td><td align="right">等效效率 180.112%</td>
      <td align="right">210.552</td><td align="right">等效效率 308.004%</td>
    </tr>
    <tr>
      <td align="left">训练 MFU</td><td align="right">3.172% (A100)</td>
      <td align="right">5.714%</td><td align="right">对齐比 180.112%</td>
      <td align="right">9.771%</td><td align="right">对齐比 308.004%</td>
    </tr>
  </tbody>
</table>

**过程误差**　Loss 取第 701–1,200 次参数更新。Reward 取第 3,501–4,000 次 PPO 调用，按 0–1 原值显示。实测值是这 500 步的均值。误差按同一步与 A100 比较，再对 500 个绝对相对误差取平均。

**训练短测**　四卡独立运行 30 步，取第 6–30 步。从输入上卡后的前向开始，计至优化器处理和已启用的 EMA 完成。取四卡中最大的累计耗时除以 25。

<a name="验证精度"></a>

### 推理结果

同一模型在三端使用相同权重。单卡 FP32，每批 8 张，并发 1。独立运行 3 轮，每轮重新预热，精度取首轮，性能取三轮均值。

<table>
  <thead>
    <tr><th rowspan="2">模型</th><th rowspan="2">指标</th><th rowspan="2">NVIDIA 源码</th><th colspan="2">沐曦 C500</th><th colspan="2">寒武纪 MLU590</th></tr>
    <tr><th>实测值</th><th>对比值</th><th>实测值</th><th>对比值</th></tr>
  </thead>
  <tbody>
    <tr>
      <th align="center" scope="rowgroup" rowspan="4" valign="middle">ResNet50</th>
      <td align="left">Top-1</td><td align="right">75.532% (A100)</td>
      <td align="right">75.532%</td><td align="right">误差 0.000%</td>
      <td align="right">75.532%</td><td align="right">误差 0.000%</td>
    </tr>
    <tr>
      <td align="left">前向耗时 (ms)</td><td align="right">9.882 (A100)</td>
      <td align="right">4.560</td><td align="right">等效效率 281.702%</td>
      <td align="right">2.957</td><td align="right">等效效率 372.356%</td>
    </tr>
    <tr>
      <td align="left">Pipeline (ms)</td><td align="right">28.534 (A100)</td>
      <td align="right">22.885</td><td align="right">等效效率 162.089%</td>
      <td align="right">23.228</td><td align="right">等效效率 136.881%</td>
    </tr>
    <tr>
      <td align="left">推理 MFU</td><td align="right">2.122% (A100)</td>
      <td align="right">5.978%</td><td align="right">对齐比 281.689%</td>
      <td align="right">7.902%</td><td align="right">对齐比 372.340%</td>
    </tr>
    <tr>
      <th align="center" scope="rowgroup" rowspan="4" valign="middle">YOLO26s</th>
      <td align="left">mAP50–95</td><td align="right">47.3561 (A100)</td>
      <td align="right">47.3567</td><td align="right">误差 0.001%</td>
      <td align="right">47.3540</td><td align="right">误差 0.004%</td>
    </tr>
    <tr>
      <td align="left">前向耗时 (ms)</td><td align="right">10.588 (A100)</td>
      <td align="right">13.740</td><td align="right">等效效率 100.180%</td>
      <td align="right">8.122</td><td align="right">等效效率 145.256%</td>
    </tr>
    <tr>
      <td align="left">Pipeline (ms)</td><td align="right">28.843 (A100)</td>
      <td align="right">31.475</td><td align="right">等效效率 119.131%</td>
      <td align="right">29.064</td><td align="right">等效效率 110.580%</td>
    </tr>
    <tr>
      <td align="left">推理 MFU</td><td align="right">5.070% (A100)</td>
      <td align="right">5.079%</td><td align="right">对齐比 100.174%</td>
      <td align="right">7.364%</td><td align="right">对齐比 145.248%</td>
    </tr>
    <tr>
      <th align="center" scope="rowgroup" rowspan="4" valign="middle">DETR-R50</th>
      <td align="left">bbox AP</td><td align="right">39.6321 (A100)</td>
      <td align="right">39.6168</td><td align="right">误差 0.038%</td>
      <td align="right">39.6316</td><td align="right">误差 0.001%</td>
    </tr>
    <tr>
      <td align="left">前向耗时 (ms)</td><td align="right">141.323 (A100)</td>
      <td align="right">95.706</td><td align="right">等效效率 191.961%</td>
      <td align="right">67.917</td><td align="right">等效效率 231.863%</td>
    </tr>
    <tr>
      <td align="left">Pipeline (ms)</td><td align="right">253.847 (A100)</td>
      <td align="right">255.528</td><td align="right">等效效率 129.145%</td>
      <td align="right">232.222</td><td align="right">等效效率 121.805%</td>
    </tr>
    <tr>
      <td align="left">推理 MFU</td><td align="right">4.961% (A100)</td>
      <td align="right">9.524%</td><td align="right">对齐比 191.961%</td>
      <td align="right">11.504%</td><td align="right">对齐比 231.863%</td>
    </tr>
    <tr>
      <th align="center" scope="rowgroup" rowspan="4" valign="middle">PAP</th>
      <td align="left">bbox AP</td><td align="right">41.2084 (A100)</td>
      <td align="right">41.2215</td><td align="right">误差 0.032%</td>
      <td align="right">41.2216</td><td align="right">误差 0.032%</td>
    </tr>
    <tr>
      <td align="left">前向耗时 (ms)</td><td align="right">150.922 (A100)</td>
      <td align="right">121.657</td><td align="right">等效效率 161.272%</td>
      <td align="right">101.628</td><td align="right">等效效率 165.476%</td>
    </tr>
    <tr>
      <td align="left">Pipeline (ms)</td><td align="right">202.675 (A100)</td>
      <td align="right">204.851</td><td align="right">等效效率 128.619%</td>
      <td align="right">236.470</td><td align="right">等效效率 95.504%</td>
    </tr>
    <tr>
      <td align="left">推理 MFU</td><td align="right">4.165% (A100)</td>
      <td align="right">6.717%</td><td align="right">对齐比 161.270%</td>
      <td align="right">6.892%</td><td align="right">对齐比 165.474%</td>
    </tr>
  </tbody>
</table>

**精度**　分类取 ImageNet-1K 的 Top-1。检测取 COCO val2017 的 AP，IoU 为 0.50–0.95，按百分制显示。PAP 使用[作者固定参数](configs/det/pap/author_parameters.json)训练的第 100 轮权重。

**计时**　前向从输入就绪计至模型输出。Pipeline 从客户端发出请求计至收到完整结果，包含排队、传输和前后处理。稳态计时排除文件读取、模型加载、编译和预热。

### 测量明细

<details>
<summary>训练配置与单卡有效算力</summary>

单卡有效算力（TFLOP/s）= 计时窗口内的前向与反向计算量 ÷ 窗口时长 ÷ 卡数。表中轮数对应完整训练或单个 PAP 候选。

<table>
  <thead>
    <tr><th>模型</th><th>卡数 × 每卡批量</th><th>精度</th><th>训练轮数</th><th>A100</th><th>C500</th><th>MLU590</th></tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">ResNet50</td><td align="right">4 × 64</td><td align="right">FP32</td>
      <td align="right">90</td><td align="right">9.3720</td><td align="right">13.1492</td><td align="right">24.7805</td>
    </tr>
    <tr>
      <td align="left">YOLO26s</td><td align="right">4 × 32</td><td align="right">AMP</td>
      <td align="right">70</td><td align="right">4.6335</td><td align="right">8.7522</td><td align="right">8.5199</td>
    </tr>
    <tr>
      <td align="left">DETR-R50</td><td align="right">4 × 8</td><td align="right">FP32</td>
      <td align="right">150</td><td align="right">11.6209</td><td align="right">15.5525</td><td align="right">17.9565</td>
    </tr>
    <tr>
      <td align="left">PAP</td><td align="right">4 × 16</td><td align="right">FP32</td>
      <td align="right">每个候选 1 轮</td><td align="right">9.8982</td><td align="right">13.7137</td><td align="right">27.3599</td>
    </tr>
  </tbody>
</table>

YOLO26s 采用 AMP。训练时，A100 和 MLU590 关闭矩阵乘 TF32，C500 开启。出现非有限梯度时，AMP 跳过参数更新并降低缩放值。短测保留该步耗时和算量，长测按实际更新编号取 Loss。

</details>

<details>
<summary>PAP 最后五轮的验证集 Reward</summary>

每轮取 8 个候选在留出的 5,000 张图上的平均奖励。提前淘汰的候选记 0。每轮的 100 次 PPO 调用共用同一组奖励。

<table>
  <thead>
    <tr><th>搜索轮次</th><th>PPO 调用</th><th>A100</th><th>C500</th><th>C500 误差</th><th>MLU590</th><th>MLU590 误差</th></tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">36</td><td align="right">3501–3600</td><td align="right">0.154250</td>
      <td align="right">0.159875</td><td align="right">3.647%</td><td align="right">0.146375</td><td align="right">5.105%</td>
    </tr>
    <tr>
      <td align="left">37</td><td align="right">3601–3700</td><td align="right">0.171375</td>
      <td align="right">0.168375</td><td align="right">1.751%</td><td align="right">0.158875</td><td align="right">7.294%</td>
    </tr>
    <tr>
      <td align="left">38</td><td align="right">3701–3800</td><td align="right">0.172500</td>
      <td align="right">0.171750</td><td align="right">0.435%</td><td align="right">0.163250</td><td align="right">5.362%</td>
    </tr>
    <tr>
      <td align="left">39</td><td align="right">3801–3900</td><td align="right">0.172875</td>
      <td align="right">0.167750</td><td align="right">2.965%</td><td align="right">0.165000</td><td align="right">4.555%</td>
    </tr>
    <tr>
      <td align="left">40</td><td align="right">3901–4000</td><td align="right">0.171625</td>
      <td align="right">0.171125</td><td align="right">0.291%</td><td align="right">0.165750</td><td align="right">3.423%</td>
    </tr>
  </tbody>
</table>

四卡短测固定使用 A100 搜索首轮第一个候选的损失参数，每卡 16 张，输入为 512 × 512。计时范围是检测器前向至 SGD 更新，不含 PPO 策略更新。

</details>

<details>
<summary>推理吞吐量、延时与稳定性</summary>

FPS = 每轮成功处理的图像数 ÷ 该轮服务时间。冷启动单列。P95 为请求时延的第 95 百分位。最大 CV 取前向耗时、Pipeline、FPS 和 MFU 各自三轮变异系数中的最大值。

<table>
  <thead>
    <tr><th>模型</th><th>平台</th><th>预热 / 正式批数</th><th>FPS (张/秒)</th><th>冷启动 (s)</th><th>P95 (ms)</th><th>最大 CV</th></tr>
  </thead>
  <tbody>
    <tr>
      <th rowspan="3" scope="rowgroup" align="center" valign="middle">ResNet50</th>
      <td>A100</td><td align="right" rowspan="3" valign="middle">64 / 6,250</td><td align="right">278.582</td>
      <td align="right">2.097</td><td align="right">41.68</td><td align="right">1.79%</td>
    </tr>
    <tr>
      <td>C500</td><td align="right">343.096</td><td align="right">16.952</td>
      <td align="right">35.57</td><td align="right">0.30%</td>
    </tr>
    <tr>
      <td>MLU590</td><td align="right">339.397</td><td align="right">2.101</td>
      <td align="right">36.53</td><td align="right">0.23%</td>
    </tr>
    <tr>
      <th rowspan="3" scope="rowgroup" align="center" valign="middle">YOLO26s</th>
      <td>A100</td><td align="right" rowspan="3" valign="middle">64 / 625</td><td align="right">275.401</td>
      <td align="right">2.387</td><td align="right">31.64</td><td align="right">2.71%</td>
    </tr>
    <tr>
      <td>C500</td><td align="right">248.659</td><td align="right">22.592</td>
      <td align="right">34.00</td><td align="right">2.49%</td>
    </tr>
    <tr>
      <td>MLU590</td><td align="right">271.857</td><td align="right">3.921</td>
      <td align="right">31.96</td><td align="right">3.99%</td>
    </tr>
    <tr>
      <th rowspan="3" scope="rowgroup" align="center" valign="middle">DETR-R50</th>
      <td>A100</td><td align="right" rowspan="3" valign="middle">625 / 625</td><td align="right">31.497</td>
      <td align="right">4.377</td><td align="right">284.67</td><td align="right">1.76%</td>
    </tr>
    <tr>
      <td>C500</td><td align="right">31.225</td><td align="right">24.493</td>
      <td align="right">290.54</td><td align="right">0.36%</td>
    </tr>
    <tr>
      <td>MLU590</td><td align="right">34.411</td><td align="right">5.724</td>
      <td align="right">262.29</td><td align="right">3.78%</td>
    </tr>
    <tr>
      <th rowspan="3" scope="rowgroup" align="center" valign="middle">PAP</th>
      <td>A100</td><td align="right" rowspan="3" valign="middle">625 / 625</td><td align="right">39.436</td>
      <td align="right">5.471</td><td align="right">219.43</td><td align="right">0.56%</td>
    </tr>
    <tr>
      <td>C500</td><td align="right">38.924</td><td align="right">22.803</td>
      <td align="right">275.60</td><td align="right">0.44%</td>
    </tr>
    <tr>
      <td>MLU590</td><td align="right">33.763</td><td align="right">3.654</td>
      <td align="right">386.36</td><td align="right">0.44%</td>
    </tr>
  </tbody>
</table>

- ResNet50 将短边缩放至 256，中心裁剪至 224 × 224，关闭 TF32。
- YOLO26s 等比缩放并填充至 640，使用 `one2one` 分支，卷积和矩阵乘允许 TF32。
- DETR-R50 将短边缩放至 800，长边上限为 1,333，仅卷积允许 TF32。
- Faster R-CNN R50-FPN + PAP 将短边缩放至 500，长边上限为 833，关闭 TF32。

</details>

### 对比值怎么算

- **相对误差** = |实测值 − NVIDIA 基线值| ÷ |NVIDIA 基线值|。
- **时间等效效率** = (A100 耗时 × A100 总算力) ÷ (国产平台耗时 × 国产平台总算力)。训练单步、推理前向和 Pipeline 分别计算。
- **MFU** = 有效计算量 ÷ (计时时长 × 总算力)。训练计前向与反向，推理只计前向。**MFU 对齐比** = 国产平台 MFU ÷ A100 MFU。

总算力为卡数乘以单卡给定算力。A100、C500、MLU590 的单卡给定算力分别为 312、240、280 TFLOPS。比值按未舍入的原始数据计算，以百分数显示。

<details>
<summary>模型源码与实测版本</summary>

NVIDIA 基线采用 [ResNet50](https://github.com/facebookarchive/fb.resnet.torch/tree/985e569d468d23baeef5b952954dcdf3c61c5e73)、[YOLO26s](https://github.com/ultralytics/ultralytics/tree/557e95b99c24c5b0d4eb5973d5d54a20a799566a)、[DETR-R50](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0)、[PAP](https://github.com/fundamentalvision/Parameterized-AP-Loss/tree/e0ab2ff12d1e15809b1f9334e8025cac2d0651a2) 的作者实现。C500 和 MLU590 共用 [UP](https://github.com/jingfengou/UP-MultiVendor/tree/e8521d19852a49aeb1c136510f3827c27165dd5c)，按平台选择运行时和专用算子。

- **完整训练**　两端的 DETR-R50 和 MLU590 的 ResNet50 使用 [`00f5e12`](https://github.com/jingfengou/UP-MultiVendor/tree/00f5e12b4f03f2550fbc503a2fa42220993819f4)。两端的 YOLO26s 和 C500 的 ResNet50 使用 [`8309db7`](https://github.com/jingfengou/UP-MultiVendor/tree/8309db798f8adfdea35992c97eba65a590e45d26)。
- **训练长测、短测与推理**　前三个模型在两端均使用 [`2772119`](https://github.com/jingfengou/UP-MultiVendor/tree/2772119ad825137076d58c6cf7c92079727c8516)，MLU590 的 PAP 推理也使用此版本。C500 的 PAP 推理使用 [`948eb71`](https://github.com/jingfengou/UP-MultiVendor/tree/948eb71fd13d56f12a05d37510a66ba433fd0917)。
- **PAP 搜索**　两端的最后五轮搜索和四卡候选短测均使用 [`e8521d1`](https://github.com/jingfengou/UP-MultiVendor/tree/e8521d19852a49aeb1c136510f3827c27165dd5c)。

[历史精度版本 v0.1.0](https://github.com/jingfengou/UP-MultiVendor/tree/v0.1.0) 保留早期训练代码。

</details>

## Quickstart

已有服务器数据和权重时，按下面的步骤启动环境、安装 UP，随后可直接[推理](#推理)或[检查数据并训练](#下载数据与初始权重)。单张图片推理无需下载完整数据集。

### 准备环境

| 平台 | 在新服务器上安装 | 复用已有环境 |
| --- | --- | --- |
| NVIDIA | [CUDA 与 PyTorch](docs/platform/NVIDIA.md) | [A100 预装环境 `nvidia-20261226`](docs/platform/NVIDIA.md#复用预装环境) |
| 沐曦 C500 | [沐曦开发者平台](docs/platform/METAX_C500.md) | [环境镜像 `c500-20261228.1`](#使用环境镜像) |
| 寒武纪 MLU590 | [寒武纪开发者社区](docs/platform/CAMBRICON_MLU590.md) | [环境镜像 `mlu590-20261228.1`](#使用环境镜像) |
| 昇腾 910B | [CANN 与 torch-npu](docs/platform/ASCEND_910B.md) | [预装 Python 环境](docs/platform/ASCEND_910B.md#复用预装环境) |

### 使用环境镜像

C500 和 MLU590 镜像只提供运行、编译和开发环境，包含 PyTorch、平台 SDK、Python 依赖、Vim 和 Git。UP 源码、数据和权重从服务器只读挂载。其他环境直接跳到[安装](#安装)。

**1. 选择设备。** 在装有驱动和 Docker 的服务器上打开 Bash，下面两段只执行对应平台的一段。按实际分配填写物理卡号，后续步骤都在同一终端执行。

**沐曦 C500**

```bash
mx-smi
TARGET=c500
CARDS=0,1,2,3  # 单卡推理可改为 0
DEVICES=(--device=/dev/dri --device=/dev/mxcd --group-add video
         -e CUDA_VISIBLE_DEVICES="$CARDS" --shm-size=16g)
```

**寒武纪 MLU590**

```bash
cnmon
TARGET=mlu590
CARDS=(0 1 2 3)  # 单卡推理可改为 (0)
DEVICES=(--device /dev/cambricon_ctl --shm-size=64g --ulimit nofile=65536:65536)
for i in "${!CARDS[@]}"; do
  physical=${CARDS[$i]}
  DEVICES+=(--device "/dev/cambricon_dev$physical:/dev/cambricon_dev$i"
            --device "/dev/cambricon_ipcm$physical:/dev/cambricon_ipcm$i")
done
```

**2. 导入镜像。** 以下使用项目共享盘上的镜像和 [UP `8309db7`](https://github.com/jingfengou/UP-MultiVendor/tree/8309db798f8adfdea35992c97eba65a590e45d26) 源码。已有同名镜像时可跳过导入。

```bash
DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then DOCKER=(sudo docker); fi
PROJECT=/mnt/afs/oujingfeng/up
BUNDLE="$PROJECT/images"
IMAGE="up-runtime:$TARGET-20261228.1"
ARCHIVE="up-runtime-$TARGET-20261228.1.tar.gz"
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  (cd "$BUNDLE" && sha256sum -c "$ARCHIVE.sha256" && "${DOCKER[@]}" load -i "$ARCHIVE")
fi
"${DOCKER[@]}" image inspect "$IMAGE" --format '{{.Id}}'
```

**3. 选择服务器上的文件。** 共享盘已有 COCO、ImageNet、预训练骨干、YOLO26s 依赖和各平台训练的四份权重。数据中有跨目录软链接，所以将 `/mnt/afs` 只读挂载为 `/data`。

```bash
SOURCE="$PROJECT/sources/UP-MultiVendor-8309db7.tar.gz"
HOST_DATA=/mnt/afs
DATA_ROOT=/data/oujingfeng/up
HOST_CKPT="$PROJECT/weights/$TARGET"
(cd "$PROJECT/sources" && sha256sum -c UP-MultiVendor-8309db7.tar.gz.sha256)
(cd "$HOST_CKPT" && sha256sum -c SHA256SUMS)
```

<details>
<summary>使用自己服务器上的源码、数据和权重</summary>

将 `BUNDLE` 改为镜像和校验文件所在目录。用下面的路径替换第 3 步。`HOST_DATA` 直接包含 [`datasets/` 和 `pretrained/`](docs/platform/DATA.md#已有数据)，确保软链接也能在容器里解析。`HOST_CKPT` 放置需要的 `detr-r50.pth`、`resnet50.pth`、`yolo26s.pth` 或 `pap.pth`。只训练时可以挂载空权重目录。

```bash
SOURCE=/path/to/UP-MultiVendor-8309db7.tar.gz
HOST_DATA=/path/to/up-data
DATA_ROOT=/data
HOST_CKPT=/path/to/checkpoints
```

服务器已有 Git 仓库时，可用下面的命令从指定提交导出源码包。也可在联网机器上[下载该提交的源码包](https://github.com/jingfengou/UP-MultiVendor/archive/8309db798f8adfdea35992c97eba65a590e45d26.tar.gz)并传到 `$SOURCE`。

```bash
git -C /path/to/UP-MultiVendor archive --format=tar.gz --prefix=UP-MultiVendor/ \
  -o "$SOURCE" 8309db798f8adfdea35992c97eba65a590e45d26
```

</details>

**4. 启动容器。** 训练日志、检查点和推理结果写入服务器的 `$WORK/runs/`。修改挂载路径后需重新创建容器。全程离线时可在 `run` 后加 `--network=none`。

```bash
WORK="$HOME/up-work-$TARGET"
mkdir -p "$WORK"
"${DOCKER[@]}" run --rm --pull=never -it "${DEVICES[@]}" \
  --mount "type=bind,src=$SOURCE,dst=/src/UP-MultiVendor.tar.gz,readonly" \
  --mount "type=bind,src=$HOST_DATA,dst=/data,readonly" \
  --mount "type=bind,src=$HOST_CKPT,dst=/checkpoints,readonly" \
  --mount "type=bind,src=$WORK,dst=/work" \
  -e DATA_ROOT="$DATA_ROOT" -e CKPT_DIR=/checkpoints \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -w /work "$IMAGE" /bin/bash --norc
```

### 安装

**C500 和 MLU590 环境镜像**在新容器的 `/work` 中离线安装 UP。安装时自动编译本平台的专用扩展。

```bash
python -m pip install --no-index --no-build-isolation /src/UP-MultiVendor.tar.gz
python -m up prepare --help
python -c 'from up.runtime import setup_runtime; print(setup_runtime({}, purpose="inference").platform)'
```

应显示 `metax_cuda` 或 `cambricon_mlu`。扩展检查见[沐曦](docs/platform/METAX_C500.md#验证环境)和[寒武纪](docs/platform/CAMBRICON_MLU590.md#验证环境)指南。

<details>
<summary>A100、昇腾和从厂商基础镜像安装</summary>

[A100 预装环境](docs/platform/NVIDIA.md#复用预装环境)已安装 [UP `00f5e12`](https://github.com/jingfengou/UP-MultiVendor/tree/00f5e12b4f03f2550fbc503a2fa42220993819f4)，可直接推理。[昇腾预装环境](docs/platform/ASCEND_910B.md#复用预装环境)先按平台指南更新 UP。

新环境请保留平台指南设置的 `PLATFORM`，在可写工作目录执行，不要进入源码目录。已有 `./UP-MultiVendor/` 时跳过 `git clone`。

```bash
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
python -m pip install 'setuptools>=64,<81' wheel ninja
python -m pip install ./UP-MultiVendor --no-build-isolation
python -m up prepare --help
```

</details>

### 推理

**使用服务器已有的权重和图片。** 环境镜像已将本平台的权重目录挂载为 `/checkpoints`。`MODEL` 可换成 `resnet50`、`yolo26s` 或 `pap`。YOLO26s 还需[指定版本的源码](docs/platform/DATA.md#已有数据)。

```bash
MODEL=detr-r50
python -m up inference --model "$MODEL" \
  --img_path "$DATA_ROOT/datasets/coco/val2017/000000039769.jpg" \
  --ckpt "$CKPT_DIR/$MODEL.pth"
```

**自选图片和权重**时，将下面两处路径换成当前环境能访问的实际路径。`--img_path` 可指定图片或目录。DETR-R50 支持 UP 训练的完整权重（如 `ckpt_best.pth`）和官方 COCO 权重。

```bash
python -m up inference --model detr-r50 \
  --ckpt /path/to/detr-r50.pth \
  --img_path /path/to/image.jpg
```

每次推理在 `./runs/<模型名>/` 下创建独立目录，可用 `UP_ROOT` 修改输出根目录。在终端打印的 `Run directory` 下，`predictions.jsonl` 每行对应一张输入图。`vis/` 保存分类结果图和检测标注 PDF。默认只有存在置信度不低于 0.5 的框时，才会为该图生成 PDF。

<details>
<summary>在终端查看检测框或分类 Top-5</summary>

在推理时的工作目录执行，将 `MODEL` 设为刚运行的模型。示例读取该模型最近一个非空预测文件的第一张图。检测统计置信度达到 0.5 的框，并列出得分最高的 5 个。分类显示 Top-5 类别编号和名称。单图置信度与验证集精度含义不同。

```bash
MODEL=detr-r50
python - "$MODEL" <<'PY'
import json, os, sys
from pathlib import Path
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights

root = Path(os.getenv("UP_ROOT", ".")) / "runs" / sys.argv[1]
files = [p for p in root.glob("infer-*/predictions.jsonl") if p.stat().st_size]
if not files:
    raise SystemExit(f"未找到预测文件，请检查模型和目录 {root}")
path = max(files, key=lambda p: p.stat().st_mtime_ns)
with path.open(encoding="utf-8") as f:
    row = json.loads(next(f))
print(path, row["file_name"])
if "topk_idx" in row:
    names = ResNet50_Weights.DEFAULT.meta["categories"]
    for rank, i in enumerate(row["topk_idx"], 1):
        print(f"Top-{rank}  {i}  {names[i]}")
else:
    names = FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]
    if row["class_id_space"] == "foreground_1based":
        names = ["background"] + [n for n in names[1:] if n != "N/A"]
    boxes = [b for b in row["detections"] if b["score"] >= 0.5]
    print(f"{len(boxes)} 个框，坐标为 [x, y, 宽, 高]（像素）")
    for b in sorted(boxes, key=lambda b: -b["score"])[:5]:
        coords = [round(x, 1) for x in b["bbox"]]
        print(names[b["class_id"]], f'{b["score"]:.2%}', coords)
PY
```

</details>

<details>
<summary>下载官方权重和示例图片并推理</summary>

[DETR 官方 COCO 权重](https://github.com/facebookresearch/detr#model-zoo)约 159 MiB。已有同名文件可跳过对应的下载命令。下面的 SHA-256 仅用于校验这份官方权重。

```bash
curl -fL https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth -o detr-r50-e632da11.pth
curl -fL https://s3.amazonaws.com/images.cocodataset.org/val2017/000000039769.jpg -o 000000039769.jpg
echo "e632da11ec76ae67bac2f8579fbed3724e08dead7d200ca13e019b197784eadc  detr-r50-e632da11.pth" | sha256sum -c - &&
python -m up inference --model detr-r50 \
  --ckpt detr-r50-e632da11.pth \
  --img_path 000000039769.jpg
```

</details>

<details>
<summary>用验证集批量推理（四个模型通用）</summary>

先按[数据准备](#下载数据与初始权重)配置验证集。`resnet50` 使用 ImageNet-1K，`yolo26s`、`detr-r50` 和 `pap` 使用 COCO 2017。

下例用挂载的权重推理验证集前 8 张图。切换模型只需修改 `MODEL`。

```bash
MODEL=yolo26s
python -m up inference --model "$MODEL" \
  --ckpt "$CKPT_DIR/$MODEL.pth" \
  --split val --limit 8 --batch-size 8
```

</details>

### 下载数据与初始权重

**服务器已有数据**时，环境镜像已设置 `DATA_ROOT`。其他环境按[平台路径表](docs/platform/DATA.md#已有数据)设置。按需执行对应模型的检查，通过后即可训练。

```bash
python -m up prepare --model detr-r50 --root "$DATA_ROOT"
python -m up prepare --model resnet50 --root "$DATA_ROOT"
python -m up prepare --model yolo26s --root "$DATA_ROOT"
python -m up prepare --model pap --root "$DATA_ROOT"
```

**首次下载 DETR-R50 或 PAP 的训练数据**时，选择可写目录。以下命令下载 COCO 2017 训练集、验证集、实例标注和 ResNet-50 骨干。

```bash
export DATA_ROOT="$PWD/up-data"
python -m up prepare --model detr-r50 --root "$DATA_ROOT" --download
```

### 选择模型

| `--model` | 数据 | 训练初始化 |
| --- | --- | --- |
| `detr-r50` | COCO 2017，支持上面的自动下载 | ResNet-50 ImageNet 权重 |
| `resnet50` | 自备获授权的 ImageNet-1K | 随机初始化 |
| `yolo26s` | 自备 YOLO 格式 COCO 2017 | 指定版本的源码、Objects365 权重和字体 |
| [`pap`](#用-pap-训练-faster-r-cnn) | 与 DETR-R50 共用 COCO 2017 | ResNet-50 ImageNet 权重 |

```bash
MODEL=detr-r50
```

### 训练

#### 先训练一轮

四个模型共用以下命令。将 `MODEL` 设为上表中的模型名。`pap` 默认使用作者参数。`run_epochs 1` 只限制本次运行的轮数，保留完整训练的学习率计划。请确保启动时已分配四张卡。

```bash
python -m up train --model "$MODEL" --ng 4 --opts trainer.run_epochs 1
```

#### DETR-R50、ResNet50 和 YOLO26s

完整训练会新建运行目录。以 `MODEL=detr-r50` 为例，训练 150 轮，每卡 8 张图，四卡全局 batch 为 32。只有一张卡时可将 `--ng 4` 改为 `--ng 1`，全局 batch 变为 8。

```bash
python -m up train --model "$MODEL" --ng 4
```

<details>
<summary>用自己训练的 DETR-R50 权重推理</summary>

将 `RUN` 设为训练启动时打印的 `Run directory`。完成首次验证并生成 `ckpt_best.pth` 后执行。

```bash
RUN=/path/to/runs/detr-r50/train-xxxx
python -m up inference --model detr-r50 \
  --ckpt "$RUN/checkpoints/ckpt_best.pth" --split val --limit 8 --batch-size 8
```

</details>

#### 用 PAP 训练 Faster R-CNN

**使用作者参数**时，UP 直接加载[内置参数](configs/det/pap/author_parameters.json)，跳过搜索。

```bash
python -m up train --model pap --ng 4
```

**使用自己搜索的参数**时，将示例路径替换为 [PPO 搜索](#ppo-搜索-pap-参数)输出的 `final_policy.json`。

```bash
python -m up train --model pap --ng 4 \
  --opts search.kwargs.policy \
    /path/to/final_policy.json
```

### 强化学习

#### PPO 搜索 PAP 参数

PPO 用候选检测器的验证集 bbox AP 作为奖励，搜索 PAP 损失函数的参数。以下命令从 train2017 中抽取 64 张训练图和 32 张验证图，两张卡各训练一个候选，试跑一轮。

```bash
python -m up train --model pap-search --ng 2
```

试跑只导出策略和配置。可在终端打印的 `Run directory` 中找到 `final_policy.json`，再[用搜索结果训练](#用-pap-训练-faster-r-cnn)。完整搜索和断点恢复见 [PPO 指南](docs/FASTER_RCNN.md#完整搜索与复训)。

## 新平台适配

- **运行时**用 `register_backend()` 注册设备和通信后端，按平台需要适配 `set_device()`、`configure_dnn()`、`sync_batch_norm()`。
- **专用算子**按模型需要实现 `overlap()`、`naive_nms()`、`roi_align()` 等，用 `register_native_ops()` 注册。

[接入指南](docs/platform/ADDING_VENDOR.md)

## 许可证

本仓库沿用 UP 的 [Apache License 2.0](LICENSE)。第三方许可见 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics/blob/v8.3.225/LICENSE)、[YOLO26](https://github.com/ultralytics/ultralytics/blob/v8.4.0/LICENSE) 和 [DETR](up/tasks/det/plugins/detr/official/LICENSE)。
