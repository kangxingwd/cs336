

def get_pairs(vocab):
    """统计相邻token对出现频次"""
    pairs = {}
    for word, cnt in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i+1])
            pairs[pair] = pairs.get(pair, 0) + cnt
    return pairs

def merge_vocab(pair, vocab):
    """把选定的pair合并成一个新token"""
    new_vocab = {}
    a, b = pair
    for word, cnt in vocab.items():
        symbols = word.split()
        new_sym = []
        i = 0
        while i < len(symbols):
            if i < len(symbols)-1 and symbols[i]==a and symbols[i+1]==b:
                new_sym.append(a + b)
                i += 2
            else:
                new_sym.append(symbols[i])
                i += 1
        new_word = " ".join(new_sym)
        new_vocab[new_word] = cnt
    return new_vocab

if __name__ == "__main__":
    # 原始语料：这里先手工切分成【字符级初始token】，空格隔开
    # 模拟一句话：low low low new new new year year
    vocab = {
        "l o w": 3,
        "n e w": 3,
        "y e a r": 2
    }
    merges = []  # 记录合并规则，后面编码要用

    num_merges = 7  # 合并6次
    for i in range(num_merges):
        pairs = get_pairs(vocab)
        if not pairs:
            break
        best_pair = max(pairs, key=pairs.get)
        vocab = merge_vocab(best_pair, vocab)
        merges.append(best_pair)
        print(f"第{i+1}次合并: {best_pair}, vocab={vocab}")


    print("\n==== 训练结果 ====")
    print(f"vocab: {vocab}")
    print(f"merges: {merges}")

    # ----------------------
    # 写一个编码器：用学到的merges对新字符串做BPE编码
    # ----------------------
    def bpe_encode(s, merges):
        # 先拆成字符列表
        tokens = list(s)
        while True:
            pairs = []
            for i in range(len(tokens)-1):
                pairs.append( (tokens[i], tokens[i+1]) )
            # 按merges顺序找第一个可以合并的pair
            found = None
            for p in merges:
                if p in pairs:
                    found = p
                    break
            if found is None:
                break
            # 执行合并
            a,b = found
            new_tokens = []
            i=0
            while i < len(tokens):
                if i < len(tokens)-1 and tokens[i]==a and tokens[i+1]==b:
                    new_tokens.append(a+b)
                    i+=2
                else:
                    new_tokens.append(tokens[i])
                    i+=1
            tokens = new_tokens
        return tokens

    print("\n==== 编码测试 ====")
    test_str = "low"
    print(f"输入：{test_str} → BPE tokens: {bpe_encode(test_str, merges)}")
    test_str2 = "newyear"
    print(f"输入：{test_str2} → BPE tokens: {bpe_encode(test_str2, merges)}")
