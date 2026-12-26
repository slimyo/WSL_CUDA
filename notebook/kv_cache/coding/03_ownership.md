# 第 3 章配套实验　让第二次写覆盖第一条分支，再修好它

[回到正文](../03_ownership.md) · [专题目录](../00_README.md) · [系列资料表](../../SERIES.md#sources)

每段可以单独在 Python 3 中执行。用字符代替一条 KV 记录，这样读错时能直接看出它来自哪条请求。

## 1　仅复制页表，观察甲最后读到什么

```python
def fork(copy_tail):
    pool = {7: list("ABCD"), 2: list("EF..")}
    a = [7, 2]
    b = a.copy()
    if copy_tail:
        pool[9] = pool[2][:2] + [".", "."]
        a[1] = 9
    for table, token in ((a, "G"), (b, "X")):
        pool[table[1]][2] = token
    return tuple("".join(pool[t[1]][:3]) for t in (a, b))

print(fork(False), fork(True))
assert fork(False) == ("EFX", "EFX")
assert fork(True) == ("EFG", "EFX")
```

本例只有顺序执行的两次赋值。把写入顺序交换，错误结果会变成两个 EFG。若同时把 `pool[9]` 的右侧换成 `pool[2]`，两个页号都会指向同一个 Python 列表，问题重新出现。真实复制需要独立存储。

## 2　保持相同终态，换掉取消与完成的先后

```python
def release(events):
    owners, pending = {"B", "cache"}, {"read17"}
    for action in events:
        if action == "done":
            pending.discard("read17")
        else:
            owners.discard(action)
        print(action, len(owners), len(pending))
        if not owners and not pending:
            return action

assert release(["B", "cache", "done"]) == "done"
assert release(["done", "done", "B", "cache"]) == "cache"
```

第一次淘汰缓存后仍有一个读者。第二次读取先完成，即使重复确认一次也不会产生负计数。这里用集合模拟同一操作只确认一次。若允许重新分配，还要把访问编号与分配代次一起保存。上面的顺序推演没有实现真实并发保护。

## 3　让迟到的回调落在同一个页号上

页 2 已经从第 17 次分配进入第 18 次分配，新请求有两个读者。下面把回调的身份拆成页号、代次和操作号。先预测哪个字段被省略时，会把一个仍在读取的请求误判为空闲。

```python
page = (2, 18)
pending = {"r0", "r1"}
for owner, reader in [((2, 17), "r0"), ((2, 18), "r0"),
                      ((2, 18), "r0"), ((2, 18), "r1")]:
    if owner == page:
        pending.discard(reader)
    print(owner, reader, sorted(pending))
assert not pending
```

四次回调后，读者数依次为 2、1、1、0。第一次被代次检查排除，第三次是同一读者的重复确认。两道检查解决不同问题。把集合换成无条件减一的整数计数，第三次就会错误地报告空闲。这里假定旧设备操作已经真正完成，仅管理消息迟到。

## 4　区分树的保护与设备上的完成

在模型栈 `mem_cache/radix_cache.py` 找 `inc_lock_ref` 与 `dec_lock_ref`。沿父节点方向观察哪些路径会失去可淘汰资格。再看 `evict` 传给分配器的 `free_segment`，解释为什么不能直接对仍由另一条路径持有的公共节点执行这一步。

在 `mem_cache/allocator/paged.py` 对照 `set_reuse_guard_event` 与 `merge_and_sort_free`。查找有保护事件时，暂存的空闲页何时才能重新进入候选集合。这个机制展示了设备依赖的一种处理方式。前两节设计的半页复制与代次检查是教学策略，不能据此推断这个分配器使用了同一套策略。

[回到章末测试](../03_ownership.md#review) · [下一章　前缀身份](../04_identity.md)
