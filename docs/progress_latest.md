# P² 复刻 · 最新巡检

- 时间：2026-11-23 15:39
- 进度：**96.8%**（5138/5310），剩 **172 条**
- 单进程机时：4.9h　双车道折算：2.6h
- runner：0　队列：0　GPU：0% / 2MiB

## 异常

- ⚠️ runner 与 queue_v4 都不在（编排断了）
- ⚠️ depth_Qwen3-VL-4B-Thinking_5p_pp.jsonl 撞顶 57%（64/112），疑似退化循环、白烧算力
- ⚠️ depth_Qwen3-VL-4B-Thinking_4p_pp.jsonl 撞顶 53%（63/119），疑似退化循环、白烧算力

## 最近 10 次巡检

```
11-23 11:15 done=5091/5310 pct=95.9 eta=4.9h laneA=1.7 laneB=4.9 run=1 q=1 gpu=61%/12148MiB WARN:只有 1 个 runner（双车道应 2 个，另一条可能已退出）|depth_Qwen3-VL-4B-Thinking_5p_pp.jsonl 撞顶 57%（64/112），疑似退化循环、白烧算力|depth_Qwen3-VL-4B-Thinking_4p_pp.jsonl 撞顶 53%（63/119），疑似退化循环、白烧算力
11-23 12:11 done=5116/5310 pct=96.3 eta=4.9h laneA=0.9 laneB=4.9 run=1 q=1 gpu=57%/11808MiB WARN:只有 1 个 runner（双车道应 2 个，另一条可能已退出）|depth_Qwen3-VL-4B-Thinking_5p_pp.jsonl 撞顶 57%（64/112），疑似退化循环、白烧算力|depth_Qwen3-VL-4B-Thinking_4p_pp.jsonl 撞顶 53%（63/119），疑似退化循环、白烧算力
11-23 12:17 done=5118/5310 pct=96.4 eta=4.9h laneA=0.8 laneB=4.9 run=1 q=1 gpu=61%/12148MiB WARN:只有 1 个 runner（双车道应 2 个，另一条可能已退出）|depth_Qwen3-VL-4B-Thinking_5p_pp.jsonl 撞顶 57%（64/112），疑似退化循环、白烧算力|depth_Qwen3-VL-4B-Thinking_4p_pp.jsonl 撞顶 53%（63/119），疑似退化循环、白烧算力
11-23 13:12 done=5140/5310 pct=96.8 eta=4.8h laneA=0.0 laneB=4.8 run=1 q=0 gpu=97%/11010MiB WARN:只有 1 个 runner（双车道应 2 个，另一条可能已退出）|depth_Qwen3-VL-4B-Thinking_5p_pp.jsonl 撞顶 57%（64/112），疑似退化循环、白烧算力|depth_Qwen3-VL-4B-Thinking_4p_pp.jsonl 撞顶 53%（63/119），疑似退化循环、白烧算力
11-23 13:18 done=5140/5310 pct=96.8 eta=4.8h laneA=0.0 laneB=4.8 run=1 q=0 gpu=98%/12010MiB WARN:只有 1 个 runner（双车道应 2 个，另一条可能已退出）|depth_Qwen3-VL-4B-Thinking_5p_pp.jsonl 撞顶 57%（64/112），疑似退化循环、白烧算力|depth_Qwen3-VL-4B-Thinking_4p_pp.jsonl 撞顶 53%（63/119），疑似退化循环、白烧算力
11-23 13:47 done=5140/5310 pct=96.8 eta=4.8h laneA=0.0 laneB=4.8 run=1 q=0 gpu=99%/14970MiB WARN:runner 在跑但 25 分钟内无任何结果文件增长（疑似卡死/等显存）|只有 1 个 runner（双车道应 2 个，另一条可能已退出）|depth_Qwen3-VL-4B-Thinking_5p_pp.jsonl 撞顶 57%（64/112），疑似退化循环、白烧算力|depth_Qwen3-VL-4B-Thinking_4p_pp.jsonl 撞顶 53%（63/119），疑似退化循环、白烧算力
11-23 14:29 done=5138/5310 pct=96.8 eta=4.9h laneA=0.0 laneB=4.9 run=0 q=0 gpu=0%/2MiB WARN:runner 与 queue_v4 都不在（编排断了）|depth_Qwen3-VL-4B-Thinking_5p_pp.jsonl 撞顶 57%（64/112），疑似退化循环、白烧算力|depth_Qwen3-VL-4B-Thinking_4p_pp.jsonl 撞顶 53%（63/119），疑似退化循环、白烧算力|吞吐掉到基线 0%（26→0 条/小时）：不是卡死，而是可能在白烧算力，查在写文件的 秒/条 与撞顶率
11-23 14:31 done=5138/5310 pct=96.8 eta=4.9h laneA=0.0 laneB=4.9 run=0 q=0 gpu=0%/2MiB WARN:runner 与 queue_v4 都不在（编排断了）|depth_Qwen3-VL-4B-Thinking_5p_pp.jsonl 撞顶 57%（64/112），疑似退化循环、白烧算力|depth_Qwen3-VL-4B-Thinking_4p_pp.jsonl 撞顶 53%（63/119），疑似退化循环、白烧算力
11-23 15:37 done=5138/5310 pct=96.8 eta=4.9h laneA=0.0 laneB=4.9 run=0 q=0 gpu=0%/2MiB WARN:runner 与 queue_v4 都不在（编排断了）|depth_Qwen3-VL-4B-Thinking_5p_pp.jsonl 撞顶 57%（64/112），疑似退化循环、白烧算力|depth_Qwen3-VL-4B-Thinking_4p_pp.jsonl 撞顶 53%（63/119），疑似退化循环、白烧算力
11-23 15:39 done=5138/5310 pct=96.8 eta=4.9h laneA=0.0 laneB=4.9 run=0 q=0 gpu=0%/2MiB WARN:runner 与 queue_v4 都不在（编排断了）|depth_Qwen3-VL-4B-Thinking_5p_pp.jsonl 撞顶 57%（64/112），疑似退化循环、白烧算力|depth_Qwen3-VL-4B-Thinking_4p_pp.jsonl 撞顶 53%（63/119），疑似退化循环、白烧算力
```
