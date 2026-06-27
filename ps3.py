import time
import matplotlib.pyplot as plt
import sys

# ====================== 基础模块：二维标准DP / 暴力递归 ======================
def edit_distance_dp_2d(s1, s2):
    """标准二维DP，空间O(mn)"""
    m, n = len(s1), len(s2)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m+1):
        dp[i][0] = i
    for j in range(n+1):
        dp[0][j] = j
    for i in range(1, m+1):
        for j in range(1, n+1):
            cost = 0 if s1[i-1]==s2[j-1] else 1
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
    return dp[m][n]

def edit_distance_rec(s1, s2):
    """暴力递归基准"""
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)
    if s1[-1] == s2[-1]:
        return edit_distance_rec(s1[:-1], s2[:-1])
    return 1 + min(
        edit_distance_rec(s1[:-1], s2),
        edit_distance_rec(s1, s2[:-1]),
        edit_distance_rec(s1[:-1], s2[:-1])
    )

# ====================== 拓展1：一维滚动数组空间优化 DP O(min(m,n)) ======================
def edit_distance_dp_1d(s1, s2):
    """滚动一维数组，空间复杂度 O(min(m,n))"""
    # 保证s2是更短字符串，减少数组长度
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    m, n = len(s1), len(s2)
    # 仅开辟长度为n的一维数组
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if s1[i-1] == s2[j-1] else 1
            dp[j] = min(
                dp[j] + 1,        # 删除
                dp[j-1] + 1,      # 插入
                prev + cost       # 替换
            )
            prev = temp
    return dp[n]

# ====================== 拓展2：加权编辑距离（自定义三种操作代价） ======================
def weighted_edit_distance(s1, s2, insert_cost=1, delete_cost=1, sub_cost=2):
    """加权版本：可自定义插入、删除、替换权重，适配翻译打分场景"""
    m, n = len(s1), len(s2)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m+1):
        dp[i][0] = i * delete_cost
    for j in range(n+1):
        dp[0][j] = j * insert_cost
    for i in range(1, m+1):
        for j in range(1, n+1):
            base_sub = 0 if s1[i-1]==s2[j-1] else sub_cost
            dp[i][j] = min(
                dp[i-1][j] + delete_cost,
                dp[i][j-1] + insert_cost,
                dp[i-1][j-1] + base_sub
            )
    return dp[m][n]

# ====================== 拓展3：简易英文拼写纠错Demo ======================
def spell_correct(word, vocab_list):
    """输入错词，在词库中返回编辑距离最小的候选纠正词"""
    min_dist = float("inf")
    best_word = ""
    for candidate in vocab_list:
        dist = edit_distance_dp_1d(word, candidate)
        if dist < min_dist:
            min_dist = dist
            best_word = candidate
    return best_word, min_dist

# ====================== 性能测试：时间对比（原逻辑保留，新增1D DP计时） ======================
if __name__ == "__main__":
    lengths = [5, 10, 15, 20, 25]
    dp2d_time = []
    dp1d_time = []
    rec_time = []

    for l in lengths:
        s1 = "a" * l
        s2 = "b" * l

        # 2D DP计时
        t1 = time.time()
        edit_distance_dp_2d(s1, s2)
        t2 = time.time()
        dp2d_time.append((t2 - t1) * 1000)

        # 1D优化DP计时
        t3 = time.time()
        edit_distance_dp_1d(s1, s2)
        t4 = time.time()
        dp1d_time.append((t4 - t3) * 1000)

        # 暴力递归计时（长度25递归极慢，仅作对比）
        t5 = time.time()
        edit_distance_rec(s1, s2)
        t6 = time.time()
        rec_time.append((t6 - t5) * 1000)

    # 绘制完整对比图：2D DP / 1D优化DP / 暴力递归
    plt.figure(figsize=(9,6))
    plt.plot(lengths, dp2d_time, 'b-o', label='2D Standard DP (O(mn) Space)')
    plt.plot(lengths, dp1d_time, 'g-^', label='1D Rolling DP (O(min(m,n)) Space)')
    plt.plot(lengths, rec_time, 'r-s', label='Brute-force Recursion')
    plt.xlabel("String Length")
    plt.ylabel("Running Time (ms)")
    plt.title("Runtime Comparison: Recursion vs 2D DP vs Optimized 1D DP")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("runtime_full_compare.png", dpi=300)
    plt.show()

    # ---------------------- 拓展功能演示输出 ----------------------
    print("===== 拓展1：一维空间优化验证 =====")
    test_s1, test_s2 = "kitten", "sitting"
    print(f"2D DP结果: {edit_distance_dp_2d(test_s1, test_s2)}")
    print(f"1D Rolling DP结果: {edit_distance_dp_1d(test_s1, test_s2)}")
    print("两者结果完全一致，空间优化不损失精度\n")

    print("===== 拓展2：加权编辑距离演示 =====")
    # 翻译场景：替换错误惩罚更高 sub_cost=3
    w_dist = weighted_edit_distance("cat", "cut", sub_cost=3)
    print(f"字符串 cat -> cut 加权距离(替换代价3): {w_dist}\n")

    print("===== 拓展3：拼写纠错Demo =====")
    vocab = ["apple", "apply", "app", "apricot", "appear"]
    wrong_word = "appel"
    fix_word, dist = spell_correct(wrong_word, vocab)
    print(f"输入错误单词: {wrong_word}")
    print(f"推荐纠正词: {fix_word}，编辑距离: {dist}")