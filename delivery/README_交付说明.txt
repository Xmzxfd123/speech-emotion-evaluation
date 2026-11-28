交付说明（2026-11-28）

主评测包含Qwen3.8 Omni、Qwen3.5 Omni、StepAudio 3、MOSS四个模型；Qwen2-Audio不纳入本次四模型对比。
数据：原始512条，以及从其中选择的随机120条和观众严格多数一致120条。严格多数是纯音频投票中目标标签票数>50%，不是全票一致。合格181条；一致集按类别尽量均衡后类内随机抽样，无补足样本。两组重叠34条，合计206条独立音频，不能当作240条独立样本。

selection/：筛选清单CSV/JSON、随机种子、类别分布、投票数和来源哈希。
predictions/：四模型逐条预测JSONL。original512为2048行，各120条子集各480行；captions_selected206为待核验音频的声学描述。
metrics_summary.csv/json：12行模型×数据集指标。CSV以UTF-8 BOM保存，便于Excel读取。
figures/：四模型对比图、每个集合的四模型混淆矩阵，提供PNG/SVG/PDF。
confusion_matrices/：12张原始计数矩阵CSV，行=数据集标签，列=预测，invalid单列。
audio/：206条实际原音频的无损FLAC，按匿名编号命名。
review.html/review.js/style.css与review_data.json：可离线启动的人工评分页。
scripts/：推理、样本选择、交付构建和指标复算代码。推理脚本保留项目目录布局约定和依赖，不含API密钥及模型权重。

无需模型、音频或联网即可复算指标：python3 scripts/recompute_delivery_metrics.py
离线查看评分页面：python3 -m http.server 8080，然后打开 http://localhost:8080/review.html
评分默认保存在当前浏览器。点击“绑定本地JSON文件”后，可持续保存到用户选择的文件（浏览器支持时）；也可导出JSON/CSV并在本机保存。评分不是自动生成，初始全部为空。多位核验者应使用不同核验者编号并分别导出，避免覆盖同一文件。

评测口径：严格要求JSON符合emotion/evidence/confidence三个字段；格式或调用失败在准确率分母中保留并计错。Macro-F1固定对六类平均；无预测或无支持的类别F1计0。子集指标从同一次原始预测中筛选，不重新调用模型。Qwen3.5曾因限流补测，主表使用最终返回，不能当作首次调用成功率。思考组、音频变换与旧128条实验未混入本包主指标。
输入匿名化：模型只收到音频与统一提示词；数据集标签、观众投票、原文件名不进入模型请求。Qwen API temperature=0；Step temperature=0.6并重采样为24kHz PCM16；MOSS MPS BF16贪心解码。配置差异与采样随机性限制严格因果比较。完整提示词、参数、时间、输入哈希保留在JSONL及provenance中。
声学质量与证据质量没有自动真值。页面提供音频清晰度、声学描述各维度质量和各模型证据质量人工评分；模型分类正确不等于声学证据真实。CREMA-D标签为表演目标，观众多数也不是客观心理真值。
数据来源：CREMA-D，Cao et al., 2014, DOI 10.1109/TAFFC.2014.2336244；https://github.com/CheyneyComputerScience/CREMA-D 。原数据集卡标注ODbL许可，副本附于provenance/CREMA-D-dataset-card.md；音频及原始数据遵循原数据许可。

运行推理代码需置于原项目 scripts/ 下，保留 evaluation/manifest.json、evaluation/audio/、模型目录及相应虚拟环境。API凭据在本机 api-key.txt 中提供 qwen: 与 step: 字段，交付包不含凭据。MOSS源码依赖 vendor/MOSS-Audio。原始512音频未全部重复打包；206条评分音频已包含。指标复算脚本在本包中可独立运行。
