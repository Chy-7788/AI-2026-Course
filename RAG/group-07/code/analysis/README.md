# 统计分析与可视化

模块贡献：孟振浩。读取原始 2,691 题正式评测 ZIP，进行三系统的统一指标统计、Wilson 区间、题级配对 Bootstrap、精确 McNemar 检验、修正行为、耗时与典型案例分析。

准备仓库根目录 261101/task3_person1_handoff_2691.zip，并安装根目录 requirements.txt 中的统计依赖。在本目录依次运行：

    python scripts/analyze_results.py
    python scripts/extract_cases.py
    python scripts/plot_results.py
    python scripts/draw_schematics.py
    python scripts/build_metric_summary.py

结果按照 tables/、cases/、figures/ 和汇总文档分类输出。修正效果、停止行为及条件错误率采用各自固定的统计分母。
