# mooncake 客户端 slab 池修复(perf/mooncake-slab-pool 分支)

修复文件:`transfer_queue/storage/clients/mooncake_client.py`(+350/−66,生产客户端,verl 训练的每次 put/get 都走它)。
`bench/` 下三个脚本是**诊断与复现工具**,不是修复的一部分。

## 问题(两个根因,均有实测)

| 协议 | 根因 | 实测 |
|---|---|---|
| RDMA | 原客户端**每次 put/get 现场 register/unregister 调用方缓冲**,get 侧还每次新分配 | 注册 ~120ms/GB + ~2ms/次,占操作耗时 **92–98%**;裸传输能力 91–126 GB/s 被拖到 1.5–4.4 GB/s(`bench/bench_store.py`) |
| TCP | 注册免费,但**传输引擎写入冷页缓冲仅 0.25 GB/s**(热页 2.0 GB/s,8× 惩罚);原客户端 get 每次新分配 = 永远冷页 | `bench/bench_cross.py` 跨节点实测;真实训练里 trainer 取数相位 update_actor +14.8s/ref +5.2s/步 |

## 修复设计

客户端启动时分配 **4×1GB slab,注册一次、常驻复用**:
- put:序列化/拷贝直接落 slab(`batch_encode_into` 的 alloc 回调)再传;
- get:收进 slab → **clone 后解码**(`batch_decode_from` 是零拷贝、返回源缓冲视图,slab 复用会损坏已返回对象 —— 必须先拷出)→ 返回;
- 超过 slab 容量的批自动回退旧路径(回退路径加全局锁,规避已知的并发 register/unregister 崩溃);
- 常驻 slab 同时解决两个根因:RDMA 不再逐次注册,TCP 永远写热页。

配置旋钮(经 `transfer_queue.backend.MooncakeStore.*` 传入):`pool_enable`(默认 true)、`pool_slab_mb`(默认 1024)、`pool_slabs`(默认 4)。

## 验证结果

**客户端层**(`bench/bench_client.py`,正确性 9/9,含 bf16/0-dim/嵌套 dict/256MB 大对象):
video-like put 274→35.7ms、get 250→89.1ms;geo3k-like put 367→13.4ms、get 52→44ms(**8–23×**)。

**e2e**(真实 verl GRPO 训练,geo3k 异步 2×8,各臂 15 步):

| | 吞吐 tok/s | 单步 | update_actor | ref |
|---|---|---|---|---|
| SimpleStorage | 2660 | 18.2s | 13.8s | 3.3s |
| mc-TCP 修复前 | 1226 | 39.3s | 28.5s | 8.5s |
| **mc-TCP 修复后** | **2142** | **22.7s** | 17.9s | 3.6s |

差距 2.2×→1.24×。残余 ~20% = mooncake TCP 引擎热路径 ~2GB/s 单流上限 + 副本 100% 贴写入方节点(取数全跨网)+ clone 税 —— 客户端层已到边界,再进一步需引擎多流/聚合或副本放置策略。

**RDMA e2e 不变**(视频臂 312→309 tok/s,同时客户端操作快 8–23×)—— 干预实验证明常规 RL 负载下数据面传输被计算完全 overlap、不在关键路径;RDMA 与 simple 的 e2e 平局因此成立。

## 部署方式

覆盖 site-packages 内同名文件即可(TQ 以源码快照分发,勿 pip 装):
```bash
cp transfer_queue/storage/clients/mooncake_client.py \
   <python>/site-packages/transfer_queue/storage/clients/mooncake_client.py
```

## 已知边界
- mooncake 拒收 0 字节对象(错误码 -600),上游行为,与本修复无关;
- 偶发 -800 瞬时传输失败由重试(15 次)消化,每臂 ~4 次,三种后端均出现。
