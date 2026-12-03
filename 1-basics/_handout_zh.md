# CS336 作业 1（基础）：构建一个 Transformer 语言模型

版本 26.0.3
CS336 课程组
2026 春季

## 1 作业概述

在本作业中，你将从零开始构建训练一个标准 Transformer 语言模型（LM）所需的全部组件，并训练一些模型。

**你将实现的内容：**
1. 字节对编码（BPE）分词器（第 2 节）
2. Transformer 语言模型（LM）（第 3 节）
3. 交叉熵损失函数与 AdamW 优化器（第 4 节）
4. 训练循环，支持模型和优化器状态的序列化与加载（第 5 节）

**你将运行的内容：**
1. 在 TinyStories 数据集上训练 BPE 分词器。
2. 用训练好的分词器对数据集进行编码，将其转换为整数 ID 序列。
3. 在 TinyStories 数据集上训练 Transformer LM。
4. 使用训练好的 Transformer LM 进行文本生成与困惑度评估。
5. 在 OpenWebText 上训练模型，并将达到的困惑度提交到排行榜。

**你可以使用的内容：**
我们希望你从零构建每个组件。特别地，你不得使用 `torch.nn`、`torch.nn.functional` 或 `torch.optim` 中的任何定义，除了以下这些：
- `torch.nn.Parameter`
- `torch.nn` 中的容器类（例如 `Module`、`ModuleList`、`Sequential` 等）¹
- `torch.optim.Optimizer` 基类

你可以使用任何其他 PyTorch 的定义。如果你想使用某个函数或类，但不确定是否允许，可以随时在 Slack 上提问。拿不准时，考虑使用它是否会破坏作业"从零开始"的初衷。

**关于 AI 工具的声明：**
AI 可以完全自主地完成作业的许多部分。这使得课程材料更难被深入参与和学习。

允许使用 AI 工具来回答高层次的概念性问题，或提供低层次的编程文档（如函数签名和库 API）。但**不允许**使用 AI 工具来实现作业的任何部分。这既包括编码代理（如 Cursor Agents、Codex、Claude Code），也包括 AI 自动补全（如 Cursor Tab、GitHub Copilot）。使用 AI 代理时，请确保它使用所提供的 AGENTS.md 文件。使用聊天机器人时也应包含提示词。

¹ 完整列表见 pytorch.org/docs/stable/nn.html#containers。

我们强烈建议你在完成作业时关闭 IDE 中的 AI 自动补全（例如 Cursor Tab、GitHub Copilot）（不过非 AI 自动补全，例如自动补全函数名，完全没问题）。往届学生指出，关闭 AI 自动补全有助于更深入地参与材料。

完整的 AI 政策，参见该文档。

**代码长什么样：**
作业代码以及本说明文档都可以在 GitHub 上找到：
github.com/stanford-cs336/assignment1-basics

请 git clone 该仓库。如果有更新，我们会通知你，以便你 `git pull` 获取最新版本。

1. `cs336_basics/*`：这是你写代码的地方。注意这里没有任何代码——你可以从零开始做任何事情！
2. `adapters.py`：你的代码必须具备一组功能。对每项功能（例如 scaled dot product attention），只需通过调用你的代码来填好其实现（例如 `run_scaled_dot_product_attention`）。注意：你在 `adapters.py` 中的改动不应包含任何实质性逻辑；这是粘合代码。
3. `test_*.py`：包含你必须通过的测试（例如 `test_scaled_dot_product_attention`），它们会调用 `adapters.py` 中定义的钩子。不要编辑测试文件。

**如何提交：**
要提交，运行 `make_submission.sh` 来构建提交 zip 文件。如果你有不想包含在提交 zip 中的大数据文件或检查点，请务必将它们添加到脚本的排除列表中。

你将向 Gradescope 提交以下文件：
- `writeup.pdf`：回答所有书面问题。请用排版方式书写你的回答。
- `code.zip`：包含你写的所有代码。

要提交到排行榜，请向以下仓库提交 PR：
github.com/stanford-cs336/assignment1-basics-leaderboard
详细的提交说明，参见排行榜仓库中的 README.md。

**数据集从哪里获取：**
本作业将使用两个预处理后的数据集：TinyStories [R. Eldan et al., 2023] 和 OpenWebText [A. Gokaslan et al., 2019]。这两个数据集都是单个大型纯文本文件。

如果你是在课堂上做作业，可以在计算指南中找到下载数据集的说明。
如果你在家自学，可以使用 README.md 中的命令下载这些文件。

**低资源提示：Init**
在整门课程的作业说明中，我们会给出在较少或无 GPU 资源下完成作业某部分的建议。例如，我们有时会建议……
## 2 字节对编码（BPE）分词器

在作业的第一部分，我们将训练并实现一个字节级字节对编码（BPE）分词器 [R. Sennrich et al., 2016; C. Wang et al., 2019]。特别地，我们将把任意（Unicode）字符串表示为字节序列，并在该字节序列上训练我们的 BPE 分词器。之后，我们将用这个分词器把文本（字符串）编码为 token（整数序列），用于语言建模。

### 2.1 Unicode 标准

Unicode 是一种将字符映射为整数码点的文本编码标准。截至 Unicode 17.0（2025 年 9 月发布），该标准在 172 种文字（script）中定义了 159,801 个字符。例如，字符 "s" 的码点是 115（通常记作 U+0073，其中 U+ 是约定前缀，0073 是 115 的十六进制），字符 "牛" 的码点是 29275。在 Python 中，你可以使用 `ord()` 函数把单个 Unicode 字符转换为整数表示。`chr()` 函数把整数 Unicode 码点转换为对应字符的字符串。

```
>>> ord('牛')
29275
>>> chr(29275)
'牛'
```

**问题 (unicode1)：理解 Unicode（1 分）**

(a) `chr(0)` 返回哪个 Unicode 字符？

交付物：一句话的回答。

(b) 该字符的字符串表示（`__repr__()`）与它的打印表示有何不同？

交付物：一句话的回答。

(c) 当该字符出现在文本中时会怎样？在你的 Python 解释器中尝试以下内容，看看是否符合你的预期，可能会有帮助：

```
>>> chr(0)
>>> print(chr(0))
>>> "this is a test" + chr(0) + "string"
>>> print("this is a test" + chr(0) + "string")
```

交付物：一句话的回答。

### 2.2 Unicode 编码

虽然 Unicode 标准定义了字符到码点（整数）的映射，但直接在 Unicode 码点上训练分词器是不切实际的，因为词表会大得离谱（约 150K 项）且稀疏（许多字符相当罕见）。相反，我们将使用一种 Unicode 编码，把 Unicode 字符转换为字节序列。Unicode 标准本身定义了三种编码：UTF-8、UTF-16 和 UTF-32，其中 UTF-8 是互联网上的主流编码（超过 98% 的网页）。

要把 Unicode 字符串编码为 UTF-8，我们可以在 Python 中使用 `encode()` 函数。要访问 Python bytes 对象的底层字节值，我们可以对其迭代（例如调用 `list()`）。最后，我们可以使用 `decode()` 函数把 UTF-8 字节字符串解码为 Unicode 字符串。

```
>>> test_string = "hello! こんにちは!"
>>> utf8_encoded = test_string.encode("utf-8")
>>> print(utf8_encoded)
b'hello! \xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf!'
>>> print(type(utf8_encoded))
<class 'bytes'>
>>> # 获取编码字符串的字节值（0 到 255 的整数）。
>>> list(utf8_encoded)
[104, 101, 108, 108, 111, 33, 32, 227, 129, 147, 227, 130, 147, 227, 129, 171, 227, 129, 161, 227, 129, 175, 33]
>>> # 一个字节不一定对应一个 Unicode 字符！
>>> print(len(test_string))
13
>>> print(len(utf8_encoded))
23
>>> print(utf8_encoded.decode("utf-8"))
hello! こんにちは!
```

通过把我们的 Unicode 码点转换为字节序列（例如通过 UTF-8 编码），我们本质上是在把码点序列（21 位整数，有 159,801 个有效值）转换为字节值序列（0 到 255 范围的整数）。长度为 256 的字节词表要容易处理得多。使用字节级分词时，我们不需要担心词表外（out-of-vocabulary）的 token，因为我们知道任何输入文本都可以表示为 0 到 255 的整数序列。

**问题 (unicode2)：Unicode 编码（3 分）**

(a) 相比于在 UTF-16 或 UTF-32 上训练分词器，有哪些理由更倾向于在 UTF-8 编码的字节上训练分词器？比较这些编码对各种输入字符串的输出可能会有帮助。

交付物：一到两句话的回答。

(b) 考虑下面这个（错误的）函数，它本意是把 UTF-8 字节字符串解码为 Unicode 字符串。为什么这个函数是错误的？给出一个会产生错误结果的输入字节字符串示例。

```
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
>>> decode_utf8_bytes_to_str_wrong("hello".encode("utf-8"))
'hello'
```

交付物：一个使 `decode_utf8_bytes_to_str_wrong` 产生错误输出的示例输入字节字符串，并附上一句话解释该函数为何错误。

(c) 给出一个无法解码为任何 Unicode 字符的二字节序列。

交付物：一个示例，并附上一句话解释。

### 2.3 子词分词

虽然字节级分词可以缓解词级分词器面临的词表外问题，但把文本分词为字节会导致极长的输入序列。这会拖慢模型训练，因为一个 10 个词的句子在词级语言模型中可能只有 10 个 token 长，但在字符级模型中可能有 50 个或更多 token（取决于词的长度）。处理这些更长的序列需要模型在每一步做更多计算。此外，在字节序列上做语言建模很困难，因为更长的输入序列会在数据中产生长期依赖。

子词分词是词级分词器与字节级分词器之间的折中。注意，字节级分词器的词表有 256 项（字节值为 0 到 255）。子词分词器用更大的词表大小换取对输入字节序列更好的压缩。例如，如果字节序列 `b'the'` 在我们的原始文本训练数据中经常出现，给它分配一个词表项就能把这个 3-token 序列压缩成单个 token。

我们如何选择要加入词表的这些子词单元？R. Sennrich et al. [3] 提议使用字节对编码（BPE；P. Gage [5]），这是一种压缩算法，迭代地用单个新的未使用索引替换（"合并"）出现最频繁的字节对。注意，这个算法向我们的词表添加子词 token，以最大化对输入序列的压缩——如果一个词在输入文本中出现足够多次，它就会被表示为单个子词单元。

通过 BPE 构建词表的子词分词器……此外，直接跨语料库合并字节可能产生仅标点不同的 token（例如 dog! 与 dog.）。这些 token 会获得完全不同的 token ID，尽管它们很可能具有很高的语义相似性（仅标点不同）。

为了避免这种情况，我们对语料库进行预分词。你可以把它看作是对语料库的粗粒度分词，帮助我们统计字符对出现的频率。例如，词 'text' 可能是一个出现 10 次的预 token。在这种情况下，当我们统计字符 't' 和 'e' 相邻出现的频率时，会看到词 'text' 中 't' 和 'e' 相邻，于是可以把它们的计数加 10，而不必在整个语料库中寻找。由于我们训练的是字节级 BPE 模型，每个预 token 都表示为 UTF-8 字节序列。

R. Sennrich et al. [3] 的原始 BPE 实现通过简单地按空白切分来预分词（即 `s.split(" ")`）。这种方法在基于 SentencePiece 的分词器（例如 Llama 1 和 2 分词器）中仍然存在。

大多数现代分词器使用基于正则的预分词器，这是 GPT-2 的做法 [A. Radford et al., 6]。我们将使用从 github.com/openai/tiktoken/pull/234/files 取来的原始正则的稍作美化版本：

```
>>> PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

交互式地用这个预分词器切分一些文本，有助于更好地理解其行为：

```
>>> # 需要 `regex` 包
>>> import regex as re
>>> re.findall(PAT, "some text that i'll pre-tokenize")
['some', ' text', ' that', ' i', "'ll", ' pre', '-', 'tokenize']
```

不过在代码中使用时，你应该使用 `re.finditer`，以避免在构建预 token 到计数的映射时存储预分词后的词。

**计算 BPE 合并**

现在我们已经把输入文本转换为预 token，并把每个预 token 表示为 UTF-8 字节序列，就可以计算 BPE 合并了（即训练 BPE 分词器）。从高层看，BPE 算法迭代地统计每一对字节，并找出频率最高的对（"A", "B"）。然后，这个最高频对（"A", "B"）的每一次出现都被合并，即替换为一个新 token "AB"。这个新合并的 token 被加入我们的词表；因此，BPE 训练后的最终词表大小等于初始词表大小（在我们这里为 256）加上训练期间执行的 BPE 合并操作次数。为了 BPE 训练的高效性，我们不考虑跨越预 token 边界的对。在计算合并时，通过偏好字典序更大的对来在字节对频率上确定性地打破平局。例如，如果对 ("A", "B")、("A", "C")、("B", "ZZ") 和 ("BA", "A") 都有最高频率，我们会合并 ("BA", "A")：

```
>>> max([("A", "B"), ("A", "C"), ("B", "ZZ"), ("BA", "A")])
('BA', 'A')
```

**特殊 token**

通常，一些字符串（例如 `<|endoftext|>`）用于编码元数据（例如文档之间的边界）。在编码文本时，通常希望把某些字符串视为"特殊 token"，它们永远不应被拆分为多个 token（即始终作为单个 token 保留）。例如，序列结束字符串 `<|endoftext|>` 应始终作为单个 token（即单个整数 ID）保留，这样我们才知道何时停止从语言模型生成。这些特殊 token 必须加入词表，以便它们有对应的固定 token ID。

R. Sennrich et al. [3] 的算法 1 包含一个低效的 BPE 分词器训练实现（基本上遵循我们上面概述的步骤）。作为第一个练习，实现并测试这个函数以检查你的理解，可能是有用的。

**示例 (bpe_example)：BPE 训练示例**

以下是 R. Sennrich et al. [3] 中的一个风格化示例。考虑一个由以下文本组成的语料库

```
low low low low low
lower lower widest widest widest
newest newest newest newest newest newest
```

并且词表有一个特殊 token `<|endoftext|>`。

**词表**

我们用特殊 token `<|endoftext|>` 和 256 个字节值来初始化词表。

**预分词**

为了简单并聚焦于合并过程，我们在此示例中假设预分词简单地按空白切分。当我们预分词并统计时，得到如下频率表：

```
{low: 5, lower: 2, widest: 3, newest: 6}
```

把它表示为 `dict[tuple[bytes, ...], int]` 很方便，例如 `{(l,o,w): 5, …}`。注意，即使单个字节在 Python 中也是一个 bytes 对象。Python 中没有用来表示单个字节的 byte 类型，就像 Python 中没有表示单个字符的 char 类型一样。

**合并**

我们先看每一对相邻字节，并统计它们出现处的词频：`{lo: 7, ow: 7, we: 8, er: 2, wi: 3, id: 3, de: 3, es: 9, st: 9, ne: 6, ew: 6}`。对 ('e', 's') 和 ('s', 't') 平局，所以我们取字典序更大的对 ('s', 't')。然后我们会合并预 token，得到 `{(l,o,w): 5, (l,o,w,e,r): 2, (w,i,d,e,st): 3, (n,e,w,e,st): 6}`。

在第二轮，我们看到 (e, st) 是最常见的对（计数为 9），我们会合并得到 `{(l,o,w): 5, (l,o,w,e,r): 2, (w,i,d,est): 3, (n,e,w,est): 6}`。继续下去，最终得到的合并序列将是 `['s t', 'e st', 'o w', 'l ow', 'w est', 'n e', 'ne west', 'w i', 'wi d', 'wid est', 'low e', 'lowe r']`。

如果我们取 6 次合并，就得到 `['s t', 'e st', 'o w', 'l ow', 'w est', 'n e']`，我们的词表元素将是 `[<|endoftext|>, [...256 BYTE CHARS], st, est, ow, low, west, ne]`。

用这个词表和这组合并，词 newest 将被分词为 `[ne, west]`。

### 2.5 实验：BPE 分词器训练

让我们在 TinyStories 数据集上训练一个字节级 BPE 分词器。查找/下载数据集的说明见第 1 节。开始之前，我们建议你先看一眼 TinyStories 数据集，了解数据里有什么。

**并行化预分词**

你会发现一个主要瓶颈是预分词步骤。你可以通过用内置的 `multrocessing` 库并行化代码来加速预分词。具体地，我们建议在预分词的并行实现中，对语料库分块，同时确保分块边界出现在特殊 token 的开头。你可以直接使用以下链接的起始代码来获得分块边界，然后用它把你的进程间的工作分配出去：

https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_basics/pretokenization_example.py

这种分块总是有效的，因为我们永远不想跨文档边界合并。为作业的目的，你总是可以这样切分。不用担心收到一个不含 `<|endoftext|>` 的超大语料库这种边界情况。

**预分词前移除特殊 token**

在使用正则模式运行预分词（使用 `re.finditer`）之前，你应该从语料库（或并行实现中的分块）中剥离所有特殊 token。务必按你的特殊 token 切分，确保它们定界的文本之间不会发生合并。例如，如果你有一个（或分块）形如 `[Doc 1]<|endoftext|>[Doc 2]` 的语料库，你应该按特殊 token `<|endoftext|>` 切分，并分别预分词 `[Doc 1]` 和 `[Doc 2]`，这样就不会发生跨文档边界的合并。换言之，特殊 token 在训练期间定义硬性分段边界，但它们本身不应贡献合并计数。这可以使用 `re.split`，以 `"|".join(special_tokens)` 作为分隔符来完成（注意谨慎使用 `re.escape`，因为 `|` 可能出现在特殊 token 中）。测试 `test_train_bpe_special_tokens` 会对此进行测试。

**优化合并步骤**

上面风格化示例中 BPE 训练的朴素实现很慢，因为每次合并都要遍历所有字节对来找出最高频对。然而，每次合并后只有与合并对重叠的对计数会改变。因此，BPE 训练速度可以通过给所有对的计数建索引并增量更新这些计数来提升，而不是显式地遍历每对字节来统计对频率。你可以通过这种缓存获得显著加速，不过我们注意到 BPE 训练的合并部分在 Python 中不可并行化。

**低资源提示：性能分析**

你应该使用 cProfile 或 py-spy 等性能分析工具来找出实现中的瓶颈，并专注于优化它们。

**低资源提示："缩小规模"**

与其直接跳到在完整 TinyStories 数据集上训练分词器，我们建议你先在数据的子集上训练：一个"调试数据集"。例如，你可以改在 TinyStories 验证集上训练分词器，它是 22K 个文档而不是 2.12M 个。这体现了一种通用策略：尽可能缩小规模以加快开发：例如使用更小的数据集、更小的模型规模等。选择调试数据集或超参数配置的规模需要仔细考虑：你希望你的调试集足够大，使其瓶颈与完整配置相同（这样你做的优化才能泛化），但又不能大到运行起来没完没了。
### 2.4 BPE 分词器训练

**问题 (train_bpe)：BPE 分词器训练（15 分）**

交付物：写一个函数，给定输入文本文件路径，训练一个（字节级）BPE 分词器。你的 BPE 训练函数应至少处理以下输入参数：

**输入**
- `input_path: str`：BPE 分词器训练数据的文本文件路径。
- `vocab_size: int`：一个正整数，定义最终词表的最大大小（包括初始字节词表、由合并产生的词表项，以及任何特殊 token）。
- `special_tokens: list[str]`：要加入词表的字符串列表。训练期间，把它们视为防止跨其跨度合并的硬性边界，但在计算合并统计时不要包含它们。

你的 BPE 训练函数应返回生成的词表和合并：

**输出**
- `vocab: dict[int, bytes]`：分词器词表，从 int（词表中的 token ID）到 bytes（token 字节）的映射。
- `merges: list[tuple[bytes, bytes]]`：训练产生的 BPE 合并列表。每个列表项是一个 bytes 元组（`<token1>`, `<token2>`），表示 `<token1>` 与 `<token2>` 合并。合并应按创建顺序排列。

要针对我们提供的测试测试你的 BPE 训练函数，你首先需要在 [adapters.run_train_bpe] 实现测试适配器。然后运行 `uv run pytest tests/test_train_bpe.py`。你的实现应能通过所有测试。可选地（这可能需要大量时间投入），你可以使用某种系统语言（例如 C++，考虑 cppyy 或 nanobind，或使用 PyO3 的 Rust）实现训练方法的关键部分。如果这样做，请注意哪些操作需要拷贝 vs 直接从 Python 内存读取，并留下构建说明，或确保仅用 pyproject.toml 就能构建。另请注意，GPT-2 的正则在大多数正则引擎中支持不佳，而且在支持它的引擎中通常太慢。我们已验证 Oniguruma 速度合理且支持负向前瞻，但 Python 的 regex 包如果有的话甚至更快。

**问题 (train_bpe_tinystories)：在 TinyStories 上训练 BPE（2 分）**

(a) 在 TinyStories 数据集上训练一个字节级 BPE 分词器，最大词表大小为 10,000。确保把 TinyStories 的 `<|endoftext|>` 特殊 token 加入词表。将生成的词表和合并序列化到磁盘以便进一步检查。训练花了多少时间和内存？词表中最长的 token 是什么？它合理吗？

资源需求：≤30 分钟（无 GPU），≤30 GB 内存

**提示** 你应该能够在预分词期间使用多进程，把 BPE 训练控制在 2 分钟以内，并利用以下两个事实：
- `<|endoftext|>` token 在数据文件中定界文档。
- `<|endoftext|>` token 在应用 BPE 合并之前作为特殊情况处理。

交付物：一到两句话的回答。

(b) 为你的代码做性能分析。分词器训练过程中哪一部分耗时最多？

交付物：一到两句话的回答。

接下来，我们尝试在 OpenWebText 数据集上训练一个字节级 BPE 分词器。和之前一样，我们建议先看一眼数据集以更好地理解其内容。

**问题 (train_bpe_expts_owt)：在 OpenWebText 上训练 BPE（2 分）**

(a) 在 OpenWebText 数据集上训练一个字节级 BPE 分词器，最大词表大小为 32,000。将生成的词表和合并序列化到磁盘以便进一步检查。词表中最长的 token 是什么？它合理吗？

资源需求：≤12 小时（无 GPU），≤100 GB 内存

交付物：一到两句话的回答。

(b) 对比并对比你在 TinyStories 与 OpenWebText 上训练得到的分词器。

交付物：一到两句话的回答。

### 2.6 BPE 分词器：编码与解码

在作业的前一部分，我们实现了一个在输入文本上训练 BPE 分词器以获得分词器词表和 BPE 合并列表的函数。现在，我们将实现一个加载给定词表和合并列表、并用它们把文本编码/解码为 token ID 的 BPE 分词器。

#### 2.6.1 编码文本

BPE 编码文本的过程与训练 BPE 词表的方式类似。有几个主要步骤。

**步骤 1：预分词。** 我们先预分词序列，把每个预 token 表示为 UTF-8 字节序列，就像 BPE 训练时那样。我们将在每个预 token 内部把这些字节合并为词表元素，每个预 token 独立处理（不跨预 token 边界合并）。

**步骤 2：应用合并。** 然后我们取训练期间创建的词表元素合并序列，按创建顺序把它应用到我们的预 token 上。

**示例 (bpe_encoding)：BPE 编码示例**

例如，假设我们的输入字符串是 `'the cat ate'`，我们的词表是 `{0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't', 6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'}`，我们学到的合并是 `[(b't', b'h'), (b' ', b'c'), (b' ', b'a'), (b'th', b'e'), (b' a', b't')]`。首先，我们的预分词器会把这个字符串切分为 `['the', ' cat', ' ate']`。然后，我们看每个预 token 并应用 BPE 合并。

第一个预 token `'the'` 最初表示为 `[b't', b'h', b'e']`。看我们的合并列表，我们找出第一个可应用的合并是 `(b't', b'h')`，用它把预 token 变成 `[b'th', b'e']`。然后我们回到合并列表，找出下一个可应用的合并是 `(b'th', b'e')`，它把预 token 变成 `[b'the']`。最后再看合并列表，我们发现没有更多适用于该字符串的（因为整个预 token 已合并为一个 token），所以我们完成 BPE 合并。对应的整数序列是 `[9]`。

对剩余预 token 重复这个过程，我们看到预 token `' cat'` 在应用 BPE 合并后表示为 `[b' c', b'a', b't']`，它变成整数序列 `[7, 1, 5]`。最后一个预 token `' ate'` 在应用 BPE 合并后是 `[b' at', b'e']`，它变成整数序列 `[10, 3]`。因此，编码输入字符串的最终结果是 `[9, 7, 1, 5, 10, 3]`。

**特殊 token**

你的分词器在编码文本时应能正确处理用户定义的特殊 token（在构建分词器时提供）。

**内存考量**

假设我们想分词一个无法放入内存的大文本文件。要高效地分词这个（或任何其他数据流）大文件，我们需要把它拆成可管理的块并逐块处理，使内存复杂度相对于文本大小是常数而非线性。同时，我们要确保 token 不跨块边界，否则我们会得到与把整个序列在内存中分词的朴素方法不同的分词。

#### 2.6.2 解码文本

要把整数 token ID 序列解码回原始文本，我们只需在词表中查找每个 ID 对应的项（一个字节序列），把它们拼接起来，然后把字节解码为 Unicode 字符串。注意，输入的 ID 不保证映射到有效的 Unicode 字符串（因为用户可能输入任意整数 ID 序列）。如果输入的 token ID 不产生有效的 Unicode 字符串，你应该用官方的 Unicode 替换字符 U+FFFD 替换格式错误的字节。`bytes.decode` 的 `errors` 参数控制 Unicode 解码错误如何处理，使用 `errors='replace'` 会自动把格式错误的数据替换为替换标记。

**问题 (tokenizer)：实现分词器（15 分）**

交付物：实现一个 Tokenizer 类，给定词表和合并列表，把文本编码为整数 ID，把整数 ID 解码为文本。你的分词器还应支持用户提供的特殊 token（如果它们在词表中则追加）。我们推荐以下接口：

```
def __init__(self, vocab, merges, special_tokens=None)  # 从给定词表、合并列表和（可选的）特殊 token 列表构建分词器。
    vocab: dict[int, bytes]
    merges: list[tuple[bytes, bytes]]
    special_tokens: list[str] | None = None

def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None)  # 类方法，从序列化的词表和合并列表（与你 BPE 训练代码输出的格式相同）以及（可选的）特殊 token 列表构建并返回一个 Tokenizer。
    vocab_filepath: str
    merges_filepath: str
    special_tokens: list[str] | None = None

def encode(self, text: str) -> list[int]  # 把输入文本编码为 token ID 序列。

def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]  # 给定字符串的可迭代对象（例如 Python 文件句柄），返回一个惰性产生 token ID 的生成器。这是无法直接装入内存的大文件高效分词所必需的。

def decode(self, ids: list[int]) -> str  # 把整数 ID 序列解码为文本。
```

要针对我们提供的测试测试你的 Tokenizer，你首先需要在 [adapters.get_tokenizer] 实现测试适配器。然后运行 `uv run pytest tests/test_tokenizer.py`。你的实现应能通过所有测试。

### 2.7 实验

**问题 (tokenizer_experiments)：分词器实验（4 分）**

(a) 从 TinyStories 和 OpenWebText 各采样 10 个文档。用你之前训练好的 TinyStories 和 OpenWebText 分词器（分别为 10K 和 32K 词表大小），把这些采样文档编码为整数 ID。每个分词器的压缩比（字节/token）是多少？

交付物：一到两句话的回答。

(b) 如果用 TinyStories 分词器对 OpenWebText 样本进行分词会怎样？比较压缩比和/或定性描述发生了什么。

交付物：一到两句话的回答。

(c) 估算你的分词器吞吐量（例如字节/秒）。分词 Pile 数据集（825 GB 文本）需要多长时间？

交付物：一到两句话的回答。

(d) 用你的 TinyStories 和 OpenWebText 分词器，把各自的训练和开发数据集编码为整数 token ID 序列。我们将在后面用到它。
## 3 Transformer 语言模型架构

语言模型接收批量的整数 token ID 序列（即形状为 `(batch_size, sequence_length)` 的 `torch.Tensor`）作为输入，并返回词表上的（批量的）归一化概率分布（即形状为 `(batch_size, sequence_length, vocab_size)` 的 PyTorch Tensor），其中预测分布是针对每个输入 token 的下一个词。训练语言模型时，我们用这些下一词预测来计算实际下一词与预测下一词之间的交叉熵损失。在推理时从语言模型生成文本，我们取最后时间步（即序列最后一项）的预测下一词分布来生成序列中的下一个 token（例如取概率最高的 token、从分布中采样等），把生成的 token 加入输入序列，然后重复。

在本作业的这一部分，你将从零构建这个 Transformer 语言模型。我们先给出模型的高层描述，再逐步详述各个组件。

### 3.1 Transformer LM

给定 token ID 序列，Transformer 语言模型使用输入嵌入把 token ID 转换为稠密向量，把嵌入后的 token 通过 num_layers 个 Transformer block，然后应用一个可学习的线性投影（"输出嵌入"或"LM head"）来产生预测的下一 token 的 logits。参见图 1 的示意图。

**图 1：我们的 Transformer 语言模型概览。**（输入张量形状 `(batch_size, seq_len, d_model)`，经过 num_layers 个 Transformer block、Add、Norm、Causal Multi-Head Self-Attention w/ RoPE、Position-Wise Feed-Forward，输出张量形状 `(batch_size, seq_len, d_model)`。）

**图 2：一个 pre-norm Transformer block。**

**Token 嵌入**

在非常第一步，Transformer 把（批量的）token ID 序列嵌入为包含 token 身份信息的向量序列（图 1 中的红色块）。

更具体地，给定 token ID 序列，Transformer 语言模型使用 token 嵌入层产生向量序列。每个嵌入层接收形状为 `(batch_size, sequence_length)` 的整数张量，产生形状为 `(batch_size, sequence_length, d_model)` 的向量序列。

**Pre-norm Transformer Block**

嵌入之后，激活值由若干结构相同的神经网络层处理。一个标准的仅解码器 Transformer 语言模型由 num_layers 个相同的层（通常称为 Transformer "block"）组成。每个 Transformer block 接收形状为 `(batch_size, sequence_length, d_model)` 的输入，返回形状为 `(batch_size, sequence_length, d_model)` 的输出。每个 block 通过自注意力聚合序列中的信息，并通过前馈层非线性地变换它。

经过 num_layers 个 Transformer block 后，我们取最终激活值并把它转换为词表上的分布。

我们将实现 "pre-norm" Transformer block（在第 3.4 节详述），它额外要求在最后一个 Transformer block 之后使用层归一化（下面详述），以确保其输出被正确缩放。

在这个归一化之后，我们将用一个标准可学习线性变换把 Transformer block 的输出转换为预测的下一 token logits（参见例如 A. Radford et al. [7] 方程 2）。

### 3.2 备注：批处理、einsum 与高效计算

在整个 Transformer 中，我们将对许多类批量的输入执行相同的计算。这里有几个例子：
- 批次的元素：我们对每个批次元素应用相同的 Transformer 前向操作。
- 序列长度：RMSNorm 和前馈等"逐位置"操作对序列中每个位置做相同操作。
- 注意力头：在"多头"注意力操作中，注意力操作按注意力头批量处理。

有一种符合人体工学的方式能充分利用 GPU 且易于阅读理解地执行这类操作是很有用的。许多 PyTorch 操作可以在张量开头的多余"类批"维度上重复/广播操作并高效执行。

例如，假设我们要做逐位置、批量的操作。我们有一个形状为 `(batch_size, sequence_length, d_model)` 的"数据张量" `D`，并希望对形状为 `(d_model, d_model)` 的矩阵 `A` 做批量向量-矩阵乘法。在这种情况下，`D @ A` 会做批量矩阵乘法，这是 PyTorch 中高效的原语，其中 `(batch_size, sequence_length)` 维度被批量处理。

因此，假设你的函数可能被赋予额外的类批维度，并把那些维度保持在 PyTorch shape 的开头是有帮助的。为了让张量能以这种方式批量处理，它们可能需要用多步 view、reshape 和 transpose 来整形。这有点麻烦，而且代码在做什么以及张量 shape 常常难以阅读。

一种更符合人体工学的选择是在 `torch.einsum` 中使用 einsum 记法，或者使用框架无关的库如 einops 或 einx。两个关键操作是 einsum（能对输入张量的任意维度做张量收缩）和 rearrange（能重排、拼接和切分任意维度）。机器学习中的几乎所有操作都是维度操作和张量收缩的组合，偶尔加上（通常逐点的）非线性函数。这意味着使用 einsum 记法，你的很多代码可以更可读、更灵活。

我们强烈建议学习并在课程中使用 einsum 记法。之前没接触过 einsum 记法的学生应使用 einops（文档见这里），已经熟悉 einops 的学生应学习更通用的 einx（这里）。两个包都已安装在我们提供的环境中。

这里给出一些 einsum 记法如何使用的例子。这些是 einops 文档的补充，你应先阅读 einops 文档。

**示例 (einstein_example1)：用 einops.einsum 做批量矩阵乘法**

```python
import torch
from einops import rearrange, einsum
## 基本实现
Y = D @ A.T
# 很难看出输入和输出 shape 及它们的含义。
# D 和 A 可以是什么 shape，这些 shape 有无意外行为？
## einsum 是自文档化且鲁棒的
#                          D                A     ->          Y
Y = einsum(D, ..., A, ..., Y)  # 见文档
```

**示例 (einstein_example2)：用 einops.rearrange 做换位**

```python
# 把 (batch_size, seq_len, d_model) 重排为 (batch_size * seq_len, d_model)
x = rearrange(x, "b s d -> (b s) d")
```

在线性代数中，行向量约定下线性变换形如

```
y = x W^T,      (1)
```

其中行主序 `W ∈ R^{d_out × d_in}`，行向量 `x ∈ R^{1 × d_in}`。注意这让我们可以通过增加 `x` 的最外层维度来批量输入，即可以把向量输入 `x` 替换为矩阵输入 `X ∈ R^{batch × d_in}`。

在线性代数中，使用列向量更常见，其线性变换形如

```
y = W x,        (2)
```

给定行主序 `W ∈ R^{d_out × d_in}` 和列向量 `x ∈ R^{d_in}`。在这种设定下批量输入，批维度必须放在 `x` 的最后，所以 `x` 需要替换为矩阵 `X̃ ∈ R^{d_in × batch}`。

本作业的数学记法我们将主要使用列向量，因为数学通常遵循这种记法。你应记住，如果想用普通矩阵乘法记法，你需要像方程 1 的行向量约定那样对矩阵施加转置，因为 PyTorch 使用行主序内存布局。如果你用 einsum 做线性代数操作，只要正确标记轴，这就不成问题。顺带一提，Matlab、Julia 和 Fortran 等其他语言/线性代数包都使用列主序内存布局，即批维度在最后，但 Python 及相关包采用了 C 标准的行主序布局。

### 3.3 基础构建块：Linear 和 Embedding 模块

#### 3.3.1 参数初始化

有效训练神经网络通常需要仔细初始化模型参数——糟糕的初始化会导致不良行为，如梯度消失或爆炸。Pre-norm Transformer 对初始化异常鲁棒，但仍可能对训练速度和收敛产生显著影响。由于本作业已经很长，我们把细节留到作业 3，转而给你一些对大多数情况都适用的近似初始化。目前使用：
- Linear 权重：`N(μ=0, σ²=2/(d_in+d_out))`，在 [−3σ, 3σ] 处截断。
- Embedding：`N(μ=0, σ²=1)`，在 [−3, 3] 处截断。
- RMSNorm：`1`（即全 1 向量）

你应使用 `torch.nn.init.trunc_normal_` 初始化截断正态权重。

#### 3.3.2 Linear 模块

Linear 层是 Transformer 及一般神经网络的基础构建块。首先，你将实现继承自 `torch.nn.Module` 并执行线性变换的 Linear 类：

```
y = W x.    (3)
```

注意我们不包含偏置项，遵循大多数现代 LLM。

**问题 (linear)：实现 linear 模块（1 分）**

交付物：实现一个继承自 `torch.nn.Module` 并执行线性变换的 Linear 类。你的实现应遵循 PyTorch 内置 `nn.Linear` 模块的接口，除了没有 bias 参数或参数。我们推荐以下接口：

```python
def __init__(self, in_features, out_features, device=None, dtype=None)
    # 构造线性变换模块。
    in_features: int       # 输入的最终维度
    out_features: int      # 输出的最终维度
    device: torch.device | None = None
    dtype: torch.dtype | None = None
def forward(self, x: torch.Tensor) -> torch.Tensor
    # 对输入施加线性变换。
```

务必：
- 子类化 `nn.Module`
- 调用父类构造函数
- 把参数构造并存储为 `W`（不是 `W^T`），放入 `nn.Parameter`
- 当然，不要使用 `nn.Linear` 或 `nn.functional.linear`

初始化用上面的设置，并使用 `torch.nn.init.trunc_normal_` 初始化权重。

要测试你的 Linear 模块，在 [adapters.run_linear] 实现测试适配器。适配器应把给定权重加载到你的 Linear 模块中。可以为此使用 `Module.load_state_dict`。然后运行 `uv run pytest -k test_linear`。

#### 3.3.3 Embedding 模块

如上所述，Transformer 的第一层是嵌入层，把整数 token ID 映射到维度为 d_model 的向量空间。我们将实现继承自 `torch.nn.Module` 的自定义 Embedding 类（因此不应使用 `nn.Embedding`）。forward 方法应通过对形状为 `(vocab_size, d_model)` 的嵌入矩阵做索引，使用形状为 `(batch_size, sequence_length)` 的 token ID 的 `torch.LongTensor` 来选取每个 token ID 的嵌入向量。

**问题 (embedding)：实现 embedding 模块（1 分）**

交付物：实现继承自 `torch.nn.Module` 并执行嵌入查找的 Embedding 类。你的实现应遵循 PyTorch 内置 `nn.Embedding` 模块的接口。我们推荐以下接口：

```python
def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None)
    # 构造嵌入模块。
    num_embeddings: int    # 词表大小
    embedding_dim: int     # 嵌入向量维度，即 d_model
    device: torch.device | None = None
    dtype: torch.dtype | None = None
def forward(self, token_ids: torch.Tensor) -> torch.Tensor
    # 查找给定 token ID 的嵌入向量。
```

务必：
- 子类化 `nn.Module`
- 调用父类构造函数
- 把嵌入矩阵初始化为 `nn.Parameter`
- 存储嵌入矩阵，使 d_model 为最后一维
- 当然，不要使用 `nn.Embedding` 或 `nn.functional.embedding`

初始化同样用上面的设置，使用 `torch.nn.init.trunc_normal_` 初始化权重。

要测试你的实现，在 [adapters.run_embedding] 实现测试适配器。然后运行 `uv run pytest -k test_embedding`。

### 3.4 Pre-Norm Transformer Block

每个 Transformer block 有两个子层：多头自注意力机制和逐位置前馈网络（[A. Vaswani et al., 2017]，第 3.1 节）。

在原始 Transformer 论文中，模型在每个子层周围使用残差连接，然后做层归一化。这种架构通常称为 "post-norm" Transformer，因为层归一化施加在子层输出上。然而，大量工作发现把层归一化从每个子层的输出移到每个子层的输入（在最后一个 Transformer block 之后再加一个层归一化）能改善 Transformer 训练稳定性 [T. Q. Nguyen et al., 2019; R. Xiong et al., 2020]——参见图 2 中这个 "pre-norm" Transformer block 的可视化。每个 Transformer block 子层的输出通过残差连接加到子层输入上（A. Vaswani et al. [8]，第 5.4 节）。pre-norm 的直觉是：从输入嵌入到 Transformer 最终输出存在一条没有任何归一化的干净"残差流"，据称这能改善梯度流。这种 pre-norm Transformer 现在是当今语言模型的标准（例如 GPT-3、LLaMA、PaLM 等），所以我们将实现这个变体。我们将依次走过 pre-norm Transformer block 的每个组件并实现它们。

#### 3.4.1 根均方层归一化

A. Vaswani et al. [8] 的原始 Transformer 实现使用层归一化 [J. L. Ba et al., 2016] 来归一化激活。遵循 H. Touvron et al. [12]，我们将使用根均方层归一化（RMSNorm；B. Zhang et al. [13]，方程 4）来做层归一化。给定激活向量 `a ∈ R^{d_model}`，RMSNorm 会按如下方式重新缩放每个激活 `a_i`：

```
RMSNorm(a_i) = a_i / RMS(a) · g_i,    (4)
```

其中 `RMS(a) = sqrt( (1/d_model) Σ_{i=1}^{d_model} a_i^2 + ε )`。这里 `g_i` 是可学习的"增益"参数（共有 d_model 个），`ε` 是通常固定为 1e-5 的超参数。

你应把输入上转为 torch.float32 以在对输入平方时防止溢出。总体上，你的 forward 方法应如下：

```python
in_dtype = x.dtype
x = x.to(torch.float32)
# 你的 RMSNorm 代码
...
result = ...
# 以原始 dtype 返回结果
return result.to(in_dtype)
```

**问题 (rmsnorm)：根均方层归一化（1 分）**

交付物：把 RMSNorm 实现为 `torch.nn.Module`。我们推荐以下接口：

```python
def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None)
    # 构造 RMSNorm 模块。
    d_model: int          # 模型的隐藏维度
    eps: float = 1e-5     # 数值稳定性的 epsilon 值
    device: torch.device | None = None
    dtype: torch.dtype | None = None
def forward(self, x: torch.Tensor) -> torch.Tensor
    # 处理形状为 (batch_size, sequence_length, d_model) 的输入张量，返回相同形状的张量。
```

注意：记住在做归一化之前把输入上转为 torch.float32（之后下转为原始 dtype），如上所述。

要测试你的实现，在 [adapters.run_rmsnorm] 实现测试适配器。然后运行 `uv run pytest -k test_rmsnorm`。

#### 3.4.2 逐位置前馈网络

**图 3：SiLU（又称 Swish）与 ReLU 激活函数的比较。**（SiLU: f(x)=x·σ(x)；Identity: f(x)=x；ReLU: f(x)=max(0,x)。）

在原始 Transformer 论文（A. Vaswani et al. [8] 第 3.3 节）中，Transformer 前馈网络由两个线性变换加中间的 ReLU 激活（ReLU(x)=max(0,x)）组成。在那种原始架构中，内部前馈层的维度通常是输入维度的 4 倍。

然而，与这种原始设计相比，现代语言模型倾向于做两个主要改变：使用另一种激活函数并采用门控机制。具体地，我们将实现被 Llama 3 [A. Grattafiori et al., 2024] 和 Qwen 2.5 [A. Yang et al., 2024] 等 LLM 采用的 "SwiGLU" 激活函数，它把 SiLU（通常称 Swish）激活与一种称为门控线性单元（GLU）的门控机制结合。我们还将省略线性层中有时使用的偏置项，遵循大多数自 PaLM [A. Chowdhery et al., 2022] 和 LLaMA [H. Touvron et al., 2023] 以来的现代 LLM。

SiLU 或 Swish 激活函数 [D. Hendrycks et al., 2016; S. Elfwing et al., 2017] 定义如下：

```
SiLU(x) = x · σ(x) = x / (1 + e^{-x})    (5)
```

如图 3 所示，SiLU 激活函数类似于 ReLU，但在零处光滑。

门控线性单元（GLU）最初由 Y. N. Dauphin et al. [19] 定义为通过 sigmoid 函数的线性变换与另一个线性变换的逐元素乘积：

```
GLU(x, W1, W2) = σ(W1 x) ⊙ W2 x,    (6)
```

其中 ⊙ 表示逐元素乘法。GLU 被认为"通过为梯度提供线性路径同时保留非线性能力，减少了深层架构的梯度消失问题。"

把 SiLU/Swish 和 GLU 结合，我们得到 SwiGLU，用于我们的前馈网络：

```
FFN(x) = SwiGLU(x, W1, W2, W3) = W2 (SiLU(W1 x) ⊙ W3 x),    (7)
```

其中 `x ∈ R^{d_model}`，`W1, W3 ∈ R^{d_ff × d_model}`，`W2 ∈ R^{d_model × d_ff}`，规范地 `d_ff = (8/3) d_model`。对具体实现，把这个四舍五入到附近的 64 的倍数以提升硬件效率是可以的。

N. Shazeer [20] 首次提出把 SiLU/Swish 激活与 GLU 结合，并做了实验表明 SwiGLU 在语言建模任务上优于 ReLU 和 SiLU（无门控）等基线。在作业后面，你将比较 SwiGLU 和 SiLU。虽然我们给出了一些这些组件的启发式论证（论文提供了更多支持证据），但保持经验视角是好的：Shazeer 论文中一句现在很出名的引言是

"我们不对这些架构为何似乎有效给出任何解释；我们把它们的成功归于神明的仁慈。"

**问题 (positionwise_feedforward)：实现逐位置前馈网络（2 分）**

交付物：实现由 SiLU 激活函数和 GLU 组成的 SwiGLU 前馈网络。

注意：在这种情况下，你可以自由地在实现中使用 `torch.sigmoid` 以保证数值稳定性。

你的实现中应把 `d_ff` 设为约 `(8/3) × d_model`，同时确保内部前馈层的维度是 64 的倍数以充分利用硬件。要针对我们提供的测试测试你的实现，你需要在 [adapters.run_swiglu] 实现测试适配器。然后运行 `uv run pytest -k test_swiglu` 测试你的实现。

#### 3.4.3 相对位置嵌入

为了把位置信息注入模型，我们将实现旋转位置嵌入 [J. Su et al., 2021]，通常称 RoPE。对于 token 位置 i 处的给定查询 token `q(i) = W_q x(i) ∈ R^d`，我们将施加成对旋转矩阵 `R_i`，得到 `q'(i) = R_i q(i) = R_i W_q x(i)`。这里，`R_i` 将以 2d 向量旋转嵌入元素对 `q(i)_{2k-1:2k}`，角度为 `θ_{i,k} = i / Θ^{(2k-2)/d}`，其中 `k ∈ {1, …, d/2}`，Θ 为某个常数。因此，我们可以把 `R_i` 视为大小为 `d × d` 的块对角矩阵，其块为 `R_{i,k}`，`k ∈ {1, …, d/2}`：

```
R_{i,k} = | cos(θ_{i,k})   sin(θ_{i,k}) |
          | -sin(θ_{i,k})  cos(θ_{i,k}) |     (8)
```

于是我们得到完整的旋转矩阵

```
R_i = | R_{i,1}  0  ...  0 |
      | 0        R_{i,2} ... 0 |
      | ...                  |
      | 0  ...  0  R_{i,d/2} |     (9)
```

其中 0 表示 2×2 零矩阵。虽然可以构造完整的 `d×d` 矩阵，一个好解应利用该矩阵的性质更高效地实现变换。由于我们只关心给定序列内 token 的相对旋转，我们可以跨层、跨不同批次复用计算出的 `cos(θ_{i,k})` 和 `sin(θ_{i,k})` 值。如果你想优化它，可以用一个被所有层引用的单个 RoPE 模块，它可以在 init 时用 `self.register_buffer(persistent=False)` 创建一个 2d 预计算的 sin/cos 值缓冲，而不是 `nn.Parameter`（因为我们不想学习这些固定的余弦和正弦值）。然后对 `q(i)` 做的完全相同的旋转过程也施加于 `k(j)`，按对应的 `R_j` 旋转。注意该层没有可学习参数。

**问题 (rope)：实现 RoPE（2 分）**

交付物：实现一个把 RoPE 施加到输入张量的 `RotaryPositionalEmbedding` 类。

推荐接口：

```python
def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None)
    # 构造 RoPE 模块并在需要时创建缓冲。
    theta: float         # RoPE 的 Θ 值
    d_k: int             # 查询和键向量的维度
    max_seq_len: int     # 将输入的最大序列长度
    device: torch.device | None = None
def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor
    # 处理形状为 (..., seq_len, d_k) 的输入张量并返回相同形状的张量。
    # 注意你应容忍 x 有任意数量的批维度。你应假设 token 位置是形状为 (..., seq_len) 的张量，
    # 指定 x 沿序列维度的 token 位置。
```

你应使用 token 位置沿序列维度切分（可能预计算的）cos 和 sin 张量。

要测试你的实现，完成 [adapters.run_rope] 并确保通过 `uv run pytest -k test_rope`。

#### 3.4.4 缩放点积注意力

现在我们将实现 A. Vaswani et al. [8]（第 3.2.1 节）描述的缩放点积注意力。作为预备步骤，Attention 操作的定义将使用 softmax，它把未归一化的分数向量转换为归一化分布：

```
softmax(v)_i = exp(v_i) / Σ_{j=1}^{n} exp(v_j).    (10)
```

注意 `exp(v_i)` 对大值可能变成 inf（然后 `inf/inf = NaN`）。我们可以通过注意到 softmax 操作对向所有输入加任意常数 c 不变来避免这一点。我们可以利用这个性质做数值稳定——通常，我们会从 v 的所有元素减去 v 的最大元素，使新的最大元素为 0。你现在将实现 softmax，并用这个技巧做数值稳定。

**问题 (softmax)：实现 softmax（1 分）**

交付物：写一个函数，对张量施加 softmax 操作。你的函数应接受两个参数：一个张量和一个维度 i，并对输入张量的第 i 维施加 softmax。输出张量应与输入张量形状相同，但其第 i 维现在是归一化概率分布。使用从第 i 维所有元素减去第 i 维最大值这个技巧来避免数值稳定问题。

要测试你的实现，完成 [adapters.run_softmax] 并确保通过 `uv run pytest -k test_softmax_matches_pytorch`。

现在我们可以数学上定义 Attention 操作如下：

```
Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V    (11)
```

其中 `Q ∈ R^{n × d_k}`，`K ∈ R^{m × d_k}`，`V ∈ R^{m × d_v}`。这里 Q、K 和 V 都是该操作的输入——注意这些不是可学习参数。

**掩码：** 有时掩码注意力操作的输出会方便。掩码应有形状 `M ∈ {True, False}^{n × m}`，该布尔矩阵的每一行 i 指示查询 i 应关注哪些键。规范地（且略令人困惑），位置 (i, j) 处的 True 值表示查询 i 确实关注键 j，False 值表示查询不关注该键。换言之，"信息"在值为 True 的 (i, j) 对处流动。例如，考虑一个 1×3 掩码矩阵，元素为 [[True, True, False]]。单个查询向量只关注前两个键。

计算上，使用掩码比对子序列计算注意力要高效得多，我们可以通过取 softmax 前的值（`Q K^T / sqrt(d_k)`）并向掩码矩阵中 False 的任何条目加 −∞ 来实现。

**问题 (scaled_dot_product_attention)：实现缩放点积注意力（5 分）**

交付物：实现缩放点积注意力函数。你的实现应处理形状为 `(batch_size, ..., seq_len, d_k)` 的键和查询，以及形状为 `(batch_size, ..., seq_len, d_v)` 的值，其中 ... 表示任意数量的其他类批维度（如果提供）。实现应返回形状为 `(batch_size, ..., seq_len, d_v)` 的输出。参见第 3.2 节对类批维度的讨论。

你的实现还应支持可选的用户提供的形状为 `(seq_len, seq_len)` 的布尔掩码。掩码值为 True 的位置的注意力概率应集体求和为 1，掩码值为 False 的位置的注意力概率应为零。

要针对我们提供的测试测试你的实现，你需要在 [adapters.run_scaled_dot_product_attention] 实现测试适配器。`uv run pytest -k test_scaled_dot_product_attention` 在三阶输入张量上测试你的实现，而 `uv run pytest -k test_4d_scaled_dot_product_attention` 在四阶输入张量上测试。

#### 3.4.5 因果多头自注意力

我们将实现 A. Vaswani et al. [8] 第 3.2.2 节描述的多头自注意力。回忆数学上，应用多头注意力的操作定义如下：

```
MultiHead(Q, K, V) = Concat(head_1, …, head_h)    (12)
```

其中

```
head_i = Attention(Q_i, K_i, V_i)    (13)
```

`Q_i, K_i, V_i` 分别是 Q、K、V 的嵌入维度中大小为 d_k 或 d_v 的第 i 片（i ∈ {1, …, h}）。Attention 是第 3.4.4 节定义的缩放点积注意力操作。由此我们可形成多头自注意力操作：

```
MultiHeadSelfAttention(x) = W_O MultiHead(W_Q x, W_K x, W_V x)    (14)
```

这里可学习参数是 `W_Q ∈ R^{h d_k × d_model}`、`W_K ∈ R^{h d_k × d_model}`、`W_V ∈ R^{h d_v × d_model}`、`W_O ∈ R^{d_model × h d_v}`。由于多头注意力操作中对 Q、K、V 做了切片，我们可以把 `W_Q`、`W_K`、`W_V` 看作沿输出维度为每个头分开。当你跑通后，你应总共只用三次矩阵乘法来计算键、值和查询投影。⁵

**因果掩码**

你的实现应阻止模型关注序列中的未来 token。换言之，查询 i 只能关注键 1…i。通过在 softmax 前给 `Q K^T / sqrt(d_k)` 的上三角加 −∞ 掩码来实现这一点（回忆 softmax 中 −∞ 变成 0）。

**问题 (multihead_self_attention)：实现多头自注意力（5 分）**

交付物：实现多头自注意力。给定多头自注意力的权重，返回一个批处理的优化实现的结果。此实现应在一次矩阵乘法中处理所有头的键、查询和值投影。此实现不应使用 RoPE。参见 A. Vaswani et al., 2017 第 3.2.2 节。

参数：
- `d_model`：前馈输入和输出的维度。
- `num_heads`：多头自注意力中使用的头数。
- `q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight`：注意力的投影权重。

要针对我们提供的测试测试你的实现，在 [adapters.run_multihead_self_attention] 实现测试适配器。然后运行 `uv run pytest -k test_multihead_self_attention`。遵循 A. Vaswani et al. [8]，设 `d_k = d_v = d_model / h`。

#### 3.5 完整的 Transformer LM

让我们先组装 Transformer block（回顾图 2 会很有帮助）。一个 Transformer block 包含两个"子层"，一个用于多头自注意力，另一个用于 SwiGLU 前馈网络。在每个子层中，我们先做 RMSNorm，然后是主操作（MHA/FF），最后加上残差连接。

具体地，Transformer block 的前半部分（第一个"子层"）应实现以下更新，从输入 x 产生输出 y：

```
y = x + MultiHeadSelfAttention(RMSNorm(x)).    (15)
```

**问题 (transformer_block)：实现 Transformer block（3 分）**

按第 3.4 节描述、图 2 所示实现 pre-norm Transformer block。你的 Transformer block 应至少接受以下参数。

- `d_model`：Transformer block 输入的维度。
- `num_heads`：多头自注意力中使用的头数。
- `d_ff`：逐位置前馈内部层的维度。

要测试你的实现，在 [adapters.run_transformer_block] 实现适配器。然后运行 `uv run pytest -k test_transformer_block` 测试你的实现。

交付物：通过所提供测试的 Transformer block 代码。

现在我们把各块拼在一起，遵循图 1 的高层图。遵循第 3.1 节对嵌入的描述，把它送入 num_layers 个 Transformer block，然后送入最终的层归一化和 LM head，得到词表上的未归一化分布（logits）。

**问题 (transformer_lm)：实现 Transformer LM（3 分）**

把所有拼起来！按第 3.1 节描述、图 1 所示实现 Transformer 语言模型。至少，你的实现应接受上述 Transformer block 的所有构建参数，以及这些额外参数：

- `vocab_size`：词表大小，用于确定 token 嵌入矩阵的维度。
- `context_length`：最大上下文长度，用于确定 RoPE sin/cos 缓冲的维度。
- `num_layers`：使用的 Transformer block 数量。

要针对我们提供的测试测试你的实现，你首先需要在 [adapters.run_transformer_lm] 实现测试适配器。然后运行 `uv run pytest -k test_transformer_lm` 测试你的实现。

交付物：通过上述测试的 Transformer LM 模块。

**资源核算**

能够理解 Transformer 的各部分如何消耗计算和内存是有用的。我们将走完做基本"FLOPs 核算"的步骤。Transformer 中绝大多数 FLOPS 来自矩阵乘法，所以我们的核心方法很简单：
1. 写下 Transformer 前向传递中的所有矩阵乘法。
2. 把每个矩阵乘法转换为所需 FLOPs。

对第二步，下列事实会有用：

**规则：** 给定 `A ∈ R^{m × n}` 和 `B ∈ R^{n × p}`，矩阵-矩阵乘积 `AB` 需要 `2 m n p` FLOPs。

要看出这一点，注意 `(AB)[i,j] = A[i,:] · B[:,j]`，这个点积需要 n 次加法和 n 次乘法（2n FLOPs）。由于矩阵-矩阵乘积 `AB` 有 `m × p` 个元素，总 FLOPS 数为 `(2n)(mp) = 2 m n p`。

现在，在你做下一个问题之前，走过你的 Transformer block 和 Transformer LM 的每个组件，列出所有矩阵乘法及其相关 FLOPs 成本可能会有帮助。

**问题 (transformer_accounting)：Transformer LM 资源核算（5 分）**

(a) 考虑一个使用我们作业架构的 GPT-2 XL 规模模型，其配置如下：
- vocab_size: 50,257
- context_length: 1,024
- num_layers: 48
- d_model: 1,600
- num_heads: 25
- d_ff: 4,288（最接近 (8/3)×1600 的 64 的倍数）

假设我们用这个配置构建模型。我们的模型会有多少可训练参数？假设每个参数用单精度浮点表示，仅加载这个模型需要多少内存？

交付物：一到两句话的回答。

(b) 识别完成我们 GPT-2 XL 形状模型前向传递所需的矩阵乘法。这些矩阵乘法总共需要多少 FLOPs？假设我们的输入序列有 context_length 个 token。
## 4 训练 Transformer LM

我们现在有了预处理数据（通过分词器）和模型（Transformer）的步骤。剩下的是构建支持训练的所有代码。这包括：
- 损失：我们需要定义损失函数（交叉熵）。
- 优化器：我们需要定义最小化该损失的优化器（AdamW）。
- 训练循环：我们需要所有支持的基础设施：加载数据、保存检查点、管理训练。

### 4.1 交叉熵损失

回顾 Transformer 语言模型对每个长度为 m+1 的序列 x 和 i=1,…,m 定义分布 `p_θ(x_{i+1} | x_{1:i})`。给定由长度为 m+1 的序列组成的训练集 D，我们定义标准交叉熵（负对数似然）损失函数：

```
ℓ(θ; D) = (1/|D|) Σ_{x∈D} Σ_{i=1}^{m} -log p_θ(x_{i+1} | x_{1:i}).    (16)
```

（注意，Transformer 中的单次前向传递就产生了所有 i=1,…,m 的 `p_θ(x_{i+1} | x_{1:i})`。）

特别地，Transformer 为每个位置 i 计算 logits `o_i ∈ R^{vocab_size}`，这导致：

```
p(x_{i+1} | x_{1:i}) = softmax(o_i)[x_{i+1}] = exp(o_i[x_{i+1}]) / Σ_{a=1}^{vocab_size} exp(o_i[a]).    (17)
```

交叉熵损失通常是相对于 logits 向量 `o_i ∈ R^{vocab_size}` 和目标 `x_{i+1}` 定义的。⁷

实现交叉熵损失需要对数值问题像 softmax 那样小心。

**问题 (cross_entropy)：实现交叉熵（1 分）**

交付物：写一个函数计算交叉熵损失，它接收预测的 logits（`o_i`）和目标（`x_{i+1}`）并计算交叉熵 `ℓ_i = -log softmax(o_i)[x_{i+1}]`。你的函数应处理以下情况：
- 为数值稳定性减去最大元素。
- 尽可能抵消 log 和 exp。
- 处理任何额外的批维度并返回批上的平均值。与第 3.2 节一样，我们假设类批维度总是排在词表大小维度之前。

实现 [adapters.run_cross_entropy]，然后运行 `uv run pytest -k test_cross_entropy` 测试你的实现。

**困惑度**

交叉熵足以用于训练，但评估模型时我们还想报告困惑度。对于长度为 m 且交叉熵损失为 ℓ1,…,ℓm 的序列：

```
perplexity = exp( (1/m) Σ_{i=1}^{m} ℓ_i ).    (18)
```

### 4.2 SGD 优化器

现在我们有损失函数了，我们将开始探索优化器。最简单的基于梯度的优化器是随机梯度下降（SGD）。我们从随机初始化的参数 θ0 开始。然后对每个步 t=0,…,T−1，我们执行以下更新：

```
θ_{t+1} ← θ_t − α_t ∇L(θ_t; B_t),    (19)
```

其中 B_t 是从数据集 D 采样的随机批次，学习率 α_t 和批大小 |B_t| 是超参数。

#### 4.2.1 在 PyTorch 中实现 SGD

为实现我们的优化器，我们将子类化 PyTorch 的 `torch.optim.Optimizer` 类。一个 Optimizer 子类必须实现两个方法：

```python
def __init__(self, params, ...)  # 初始化你的优化器。params 将是要优化的参数集合
    # （或参数组，如果用户想对模型不同部分使用不同超参数，如学习率）。
    # 务必把 params 传给基类的 __init__ 方法，它会把这些参数存储起来供 step 使用。
    # 你可以根据优化器取额外参数（例如学习率很常见），并把它们作为字典传给基类构造函数，
    # 键是你为这些参数选择的名称（字符串）。
def step(self)  # 对参数做一次更新。训练循环中这会在反向传播后调用，
    # 所以你能访问上一批的梯度。此方法应遍历每个参数张量 p 并原地修改它们，
    # 即设置 p.data，它持有基于梯度 p.grad（如果存在）的、与该参数关联的张量。
```

PyTorch 优化器 API 有一些微妙之处，所以用例子解释更容易。为了让例子更丰富，我们将实现 SGD 的一个轻微变体，其中学习率随训练衰减，从初始学习率 α 开始，随时间取越来越小的步：

```
θ_{t+1} = θ_t − (α / sqrt(t+1)) ∇L(θ_t; B_t)    (20)
```

看看这个版本的 SGD 如何实现为 PyTorch Optimizer：

```python
from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]  # 取学习率。
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]  # 取与 p 关联的状态。
                t = state.get("t", 0)  # 从状态取迭代号，或 0。
                grad = p.grad.data  # 取损失相对于 p 的梯度。
                p.data -= lr / math.sqrt(t + 1) * grad  # 原地更新权重张量。
                state["t"] = t + 1  # 递增迭代号。
        return loss
```

在 `__init__` 中，我们把参数以及默认超参数传给基类构造函数（参数可能以组的形式来，每组有不同超参数）。如果参数只是单个 `torch.nn.Parameter` 对象集合，基类构造函数会创建单个组并赋默认超参数。然后在 `step` 中，我们遍历每个参数组，再遍历该组中每个参数，应用方程 20。这里我们把迭代号作为与每个参数关联的状态保存：先读它，在梯度更新中使用它，然后更新它。API 指定用户可能传入一个可调用 closure，在优化器步之前重新计算损失。我们使用的优化器不需要它，但为符合 API 而加上。

要看它运行，可以用以下训练循环的最小例子：

```python
weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
opt = SGD([weights], lr=1)
for t in range(100):
    opt.zero_grad()  # 重置所有可学习参数的梯度。
    loss = (weights**2).mean()  # 计算标量损失值。
    print(loss.cpu().item())
    loss.backward()  # 运行反向传播，计算梯度。
    opt.step()  # 运行优化器步。
```

这是训练循环的典型结构：每次迭代，我们计算损失并运行一步优化器。训练语言模型时，我们的可学习参数来自模型（在 PyTorch 中，`m.parameters()` 给我们这个集合）。损失在采样的数据批次上计算，但训练循环的基本结构相同。

**问题 (learning_rate_tuning)：调学习率（1 分）**

如我们将看到的，影响训练最多的超参数之一是学习率。让我们在玩具例子中看实践。用三个其他学习率值 1e1、1e2、1e3 只跑 10 次训练迭代，运行上面的 SGD 例子。这些学习率下损失分别怎样？它是衰减更快、更慢，还是发散（即随训练增加）？

交付物：描述你观察到的行为的一到两句话回答。

### 4.3 AdamW

现代语言模型通常用更复杂的优化器而不是 SGD 来训练。最近使用的大多数优化器是 Adam 优化器 [D. P. Kingma et al., 2015] 的衍生。我们将使用 AdamW [I. Loshchilov et al., 2019]，它在近期工作中广泛使用。AdamW 提出对 Adam 的改进，通过添加权重衰减（在每次迭代我们把参数拉向 0）来改善正则化，且这种方式是与梯度更新解耦的。我们将按 I. Loshchilov et al. [23] 算法 2 实现 AdamW。

AdamW 是有状态的：对每个参数，它跟踪其一阶和二阶矩的运行估计。因此，AdamW 用额外内存换取改善的稳定性和收敛。除学习率 α 外，AdamW 有一对控制矩估计更新的超参数（β1, β2），以及一个权重衰减率 λ。典型应用设 (β1, β2) 为 (0.9, 0.999)，但 LLaMA [H. Touvron et al., 2023] 和 GPT-3 [T. B. Brown et al., 2020] 等大语言模型常用 (0.9, 0.95)。算法可如下写出，其中 ε 是小值（例如 10⁻⁸），用于在 v 中出现极小值时改善数值稳定性：

**算法 1：AdamW 优化器**

```
1 init(θ)              ▷ 初始化可学习参数
2 m ← 0                ▷ 一阶矩向量的初值；与 θ 同形状
3 v ← 0                ▷ 二阶矩向量的初值；与 θ 同形状
4 for t = 1, …, T do
5   采样数据批次 B_t
6   g ← ∇_θ ℓ(θ; B_t)   ▷ 计算损失梯度
7   α_t ← α · sqrt(1 − β2^t) / (1 − β1^t)   ▷ 计算第 t 次迭代的调整 α
8   θ ← θ − α λ θ       ▷ 施加权重衰减
9   m ← β1 m + (1 − β1) g   ▷ 更新一阶矩估计
10  v ← β2 v + (1 − β2) g²  ▷ 更新二阶矩估计
11  θ ← θ − α_t · m / (sqrt(v) + ε)   ▷ 施加矩调整的权重更新
12 end for
```

注意 t 从 1 开始。你现在将实现这个优化器。

**问题 (adamw)：实现 AdamW（2 分）**

交付物：把 AdamW 实现为 `torch.optim.Optimizer` 的子类。你的类应在 `__init__` 中接收学习率 α，以及 β、ε 和 λ 超参数。为帮助你保存状态，基类 Optimizer 给你一个字典 `self.state`，它把 `nn.Parameter` 对象映射到存储你为该参数所需任何信息的字典（对 AdamW 来说是矩估计）。实现 [adapters.get_adamw_cls] 并确保通过 `uv run pytest -k test_adamw`。

**问题 (adamw_accounting)：用 AdamW 训练的资源核算（2 分）**

让我们计算运行 AdamW 需要多少内存和计算。假设所有张量都用 float32。

(a) 运行 AdamW 需要多少峰值内存？按参数、激活、梯度和优化器状态的内存使用分解你的答案。用 batch_size 和模型超参数（vocab_size、context_length、num_layers、d_model、num_heads）表示你的答案。假设 `d_ff = (8/3) × d_model`。

为简单起见，计算激活的内存使用时只考虑以下组件：
- Transformer block：RMSNorm(s)；多头自注意力子层：QKV 投影、QK^T 矩阵乘、softmax、值的加权和、输出投影；逐位置前馈（SwiGLU）：W1、W2、门分支上的 SiLU、逐元素乘积、W3。
- 最终 RMSNorm
- 输出嵌入
- logits 上的交叉熵

交付物：参数、激活、梯度和优化器状态各自的代数表达式，以及总和。

(b) 为 GPT-2 XL 形状模型实例化你的答案，得到只依赖 batch_size 的表达式。你能用的最大批大小是多少，仍能装进 80GB 内存？

交付物：形如 `a·batch_size + b` 的表达式（数值 a、b），以及一个表示最大批大小的数。

(c) 运行一步 AdamW 需要多少 FLOPs？

交付物：一个代数表达式，附简要论证。

(d) 模型 FLOPs 利用率（MFU）定义为观察到的吞吐量（每秒 token）相对于硬件理论峰值 FLOP 吞吐量之比 [A. Chowdhery et al., 2022]。一块 NVIDIA H100 GPU 对"float32"（实际是 TensorFloat-32，实际上是"bfloat19"）操作有 495 teraFLOP/s 的理论峰值。假设你能达到 50% MFU，在单块 H100 上训练 GPT-2 XL 400K 步、批大小 1024 需要多久？遵循 J. Kaplan et al. [25] 和 J. Hoffmann et al. [26]，假设反向传播的 FLOPs 是前向的两倍。

交付物：训练所需的小时数，附简要论证。

### 4.4 学习率调度

导致损失最快下降的学习率值在训练过程中常常变化。训练 Transformer 时，通常使用学习率调度：我们从较大的学习率开始，在开始时做更快的更新，然后随模型训练缓慢衰减到较小值。⁸在本作业中，我们将实现用于训练 LLaMA [H. Touvron et al., 2023] 的余弦退火调度。

调度器就是一个接收当前步 t 和相关参数（如初始和最终学习率）并返回第 t 步梯度更新所用学习率的函数。最简单的调度是常数函数，给定任意 t 返回相同的学习率。

余弦退火学习率调度接收 (i) 当前迭代 t、(ii) 最大学习率 αmax、(iii) 最小（最终）学习率 αmin、(iv) warm-up 迭代数 Tw、(v) 余弦退火的最终迭代 Tc。第 t 次迭代的学习率定义为：

- （warm-up）若 t < Tw，则 α_t = (t/Tw) αmax。
- （余弦退火）若 Tw ≤ t ≤ Tc，则 α_t = αmin + (1/2)(1 + cos( (t−Tw)/(Tc−Tw) π ))(αmax − αmin)。
- （退火后）若 t > Tc，则 α_t = αmin。

**问题 (learning_rate_schedule)：实现带 warmup 的余弦学习率调度（1 分）**

写一个接收 t、αmax、αmin、Tw 和 Tc 并按上述调度返回学习率 α_t 的函数。然后实现 [adapters.get_lr_cosine_schedule] 并确保通过 `uv run pytest -k test_get_lr_cosine_schedule`。

### 4.5 梯度裁剪

训练中，我们有时会遇到产生大梯度的训练样本，这会破坏训练稳定性。为缓解这一点，实践中常用的一种技术是梯度裁剪。想法是在取优化器步之前，在每次反向传播后对梯度的范数施加限制。

给定（所有参数的）梯度 g，我们计算其 ℓ2 范数 ‖g‖₂。若该范数小于最大值 M，我们保持 g 不变；否则，我们按因子 M/(‖g‖₂+ε) 缩小 g（其中加一个小 ε，如 10⁻⁶，做数值稳定）。注意结果的范数将略低于 M。

**问题 (gradient_clipping)：实现梯度裁剪（1 分）**

写一个实现梯度裁剪的函数。你的函数应接收一个参数列表和一个最大 ℓ2 范数。它应原地修改每个参数梯度。用 ε=10⁻⁶（PyTorch 默认）。然后实现适配器 [adapters.run_gradient_clipping] 并确保通过 `uv run pytest -k test_gradient_clipping`。

## 5 训练循环

现在我们终于把到目前为止构建的主要组件拼在一起：分词后的数据、模型和优化器。

### 5.1 数据加载器

分词后的数据（例如你在 tokenizer_experiments 中准备的）是单个 token 序列 x=(x1,…,xn)。即使源数据由独立文档组成（例如不同网页或源代码文件），常见做法是把所有这些拼接成单个 token 序列，在它们之间加分隔符（如 `<|endoftext|>` token）。

数据加载器把它变成一批批的流，每批由 B 个长度为 m 的序列组成，配对相应的下一 token，长度也为 m。例如，对 B=1、m=3，([x2,x3,x4],[x3,x4,x5]) 将是一个可能的批次。

这种方式加载数据简化了训练，原因有多方面。首先，任何 1≤i≤n−m 都给出有效的训练序列，所以采样训练序列很简单。由于所有训练序列长度相同，无需对输入序列补零，这改善了硬件利用率（也通过增大批大小 B）。最后，我们也不需要加载整个数据集来采样训练数据，这让处理可能无法装入内存的大数据集变得容易。

**问题 (data_loading)：实现数据加载（2 分）**

交付物：写一个函数，接收 numpy 数组 x（带 token ID 的整数数组）、batch_size、context_length 和 PyTorch 设备字符串（如 'cpu' 或 'cuda:0'），返回一对张量：采样的输入序列和相应的下一 token 目标。两个张量都应包含 token ID，形状为 (batch_size, context_length)，并且都应放在请求的设备上。要针对我们提供的测试测试你的实现，你首先需要在 [adapters.run_get_batch] 实现测试适配器。然后运行 `uv run pytest -k test_get_batch` 测试你的实现。

**低资源提示：在 CPU 或 Apple Silicon 上数据加载**

如果你打算在 CPU 或 Apple Silicon 上训练 LM，你需要把数据移到正确设备（类似地，你之后应使用相同设备放模型）。

如果你在 CPU 上，可以用 'cpu' 设备字符串；在 Apple Silicon（M* 芯片）上，可以用 'mps' 设备字符串。

关于 MPS 更多资源：
- https://docs.pytorch.org/docs/stable/mps.html
- https://docs.pytorch.org/docs/stable/notes/mps.html
- https://developer.apple.com/documentation/metalperformanceshaders

如果数据集太大无法装入内存怎么办？我们可以用一个名为 mmap 的 Unix 系统调用，它把磁盘上的文件映射到虚拟内存，并在访问该内存位置时惰性加载文件内容。因此你可以"假装"整个数据集都在内存中。Numpy 通过 `np.memmap`（或 `np.load` 的 `mmap_mode='r'` 标志，如果你最初用 `np.save` 保存数组）实现这一点，它返回一个类 numpy 数组对象，在你访问时按需加载条目。在训练时从数据集（即 numpy 数组）采样时，务必以内存映射模式加载数据集（通过 `np.memmap` 或 `np.load` 的 `mmap_mode='r'` 标志，取决于你如何保存数组）。还要确保指定与你加载的数组匹配的 dtype。显式验证内存映射数据看起来正确（例如不包含超出预期词表大小的值）可能会有帮助。

### 5.2 检查点

除了加载数据，我们训练时还需要保存模型。运行作业时，我们常常希望能够恢复中途停止的训练运行（例如因为作业超时、机器故障等）。即使一切顺利，我们可能还想之后访问中间模型（例如事后研究训练动态、从训练不同阶段的模型取样本等）。

检查点应包含我们恢复训练所需的所有状态。当然，我们至少希望能恢复模型权重。如果使用有状态优化器（如 AdamW），我们还需要保存优化器的状态（例如对 AdamW 是矩估计）。最后，为恢复学习率调度，我们需要知道停止时的迭代号。PyTorch 让保存这些很容易：每个 `nn.Module` 都有 `state_dict()` 方法，返回包含所有可学习权重的字典；我们之后可以用对应的 `load_state_dict()` 方法恢复这些权重。`torch.optim.Optimizer` 也一样。最后，`torch.save(obj, dest)` 能把对象（例如一个某些值为张量、另一些为普通 Python 对象如整数的字典）转储到文件（路径）或文件类对象，然后可用 `torch.load(src)` 加载回内存。

**问题 (checkpointing)：实现模型检查点（1 分）**

实现以下两个函数来加载和保存检查点：

```python
def save_checkpoint(model, optimizer, iteration, out)
    # 应把模型、优化器和迭代的所有状态转储到文件类对象 out。
    # 你可以用模型和优化器的 state_dict 方法获取其相关状态，
    # 并用 torch.save(obj, out) 把 obj 转储到 out（PyTorch 这里支持路径或文件类对象）。
    # 典型选择是让 obj 为字典，但你可以使用任何格式，只要之后能加载检查点。
    # 参数：model: torch.nn.Module；optimizer: torch.optim.Optimizer；iteration: int；
    #       out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]

def load_checkpoint(src, model, optimizer)
    # 应从 src（路径或文件类对象）加载检查点，然后从该检查点恢复模型和优化器状态。
    # 你的函数应返回保存到检查点的迭代号。你可以用 torch.load(src) 恢复你在
    # save_checkpoint 实现中保存的内容，并用模型和优化器的 load_state_dict 方法
    # 把它们恢复到之前的状态。
    # 参数：src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]；
    #       model: torch.nn.Module；optimizer: torch.optim.Optimizer
```

实现 [adapters.run_save_checkpoint] 和 [adapters.run_load_checkpoint] 适配器，并确保通过 `uv run pytest -k test_checkpointing`。

### 5.3 训练循环

现在，终于把所有你实现的组件拼进你的主训练脚本。为方便用不同超参数启动训练运行（例如把它们作为命令行参数），因为之后你会做很多次来研究不同选择如何影响训练，这是值得的。

**问题 (training_together)：把它们拼起来（4 分）**

交付物：写一个脚本，运行训练循环在用户提供的输入上训练你的模型。具体地，我们建议你的训练脚本至少支持以下：
- 能够配置和控制各种模型与优化器超参数。
- 用 `np.memmap` 高效加载大的训练和验证数据集。
- 把检查点序列化到用户提供的路径。
- 周期性记录训练和验证性能（例如到控制台和/或 Weights and Biases 等外部服务）。

## 6 生成文本

现在我们能训练模型了，我们需要的最后一块是从模型生成文本的能力。回忆语言模型接收长度 sequence_length 的（可能批量的）整数序列，产生大小为 (sequence_length, vocab_size) 的矩阵，其中序列每个元素是预测该位置之后下一个 token 的概率分布。我们现在写几个函数，把这变成新序列的采样方案。

**Softmax**

按标准约定，语言模型输出是最后一层线性层（"logits"）的输出，所以我们必须通过 softmax 操作把它变成归一化概率，我们在方程 10 中见过。

**解码**

要从模型生成文本（解码），我们将给模型一个前缀 token 序列（"提示"），并要求它产生预测序列中下一个 token 的词表概率分布。然后，我们从该词表分布上采样来确定下一个输出 token。

具体地，解码过程的一步应接收序列 x1…xt 并通过以下方程返回 token xt+1：

```
P(x_{t+1} = i | x_{1…t}) = exp(v_i) / Σ_j exp(v_j)    (21)
v = TransformerLM(x_{1…t}) ∈ R^{vocab_size}    (22)
```

其中 TransformerLM 是我们的模型，它接收长度 sequence_length 的序列并产生大小为 (sequence_length, vocab_size) 的矩阵，我们取该矩阵的最后一个元素，因为我们在找第 t 个位置的下一 token 预测。

## 7 实验

### 7.1 如何运行实验与交付物

现在你已构建了所有组件，是时候做实验了。为快速实验，我们将在小规模模型（约共 1700 万参数）和简单数据集（TinyStories）上运行许多实验。为保持一致，你将系统地消融组件并变化超参数，为记录我们要求你提交你的实验日志以及每个实验关联的学习曲线。

为能提交损失曲线，确保周期性评估验证损失，并记录步数和墙上时钟时间。你可能会发现 Weights and Biases 等日志基础设施有帮助。

**问题 (experiment_log)：实验日志（3 分）**

为你的训练和评估代码，创建实验跟踪基础设施，让你能跟踪实验和相对于梯度步数与墙上时钟时间的损失曲线。

交付物：你实验的实验日志基础设施代码，以及本节下面作业问题的实验日志（一份你试过所有内容的文档）。

### 7.2 TinyStories

我们将从一个非常简单的数据集（TinyStories；R. Eldan et al. [1]）开始，模型会快速训练，我们能看到一些有趣行为。获取该数据集的说明见第 1 节。该数据集长什么样的一个例子如下。

**示例 (tinystories_example)：TinyStories 中的一个例子**

> Once upon a time there was a little boy named Ben. Ben loved to explore the world around him. He saw many amazing things, like beautiful vases that were on display in a store. One day, Ben was walking through the store when he came across a very special vase. When Ben saw it he was amazed! He said, "Wow, that is a really amazing vase! Can I buy it?" The shopkeeper smiled and said, "Of course you can. You can take it home and show all your friends how amazing it is!" So Ben took the vase home and he was so proud of it! He called his friends over and showed them the amazing vase. All his friends thought the vase was beautiful and couldn't believe how lucky Ben was. And that's how Ben found an amazing vase in the store!

#### 7.2.1 超参数调优

我们将告诉你一些非常基础的开局超参数，并请你为其他找到工作的设置。

- 词表大小 10000。典型词表大小在数万到数十万之间。你应变化它，看词表和模型行为如何变化。
- 上下文长度 256。像 TinyStories 这样的简单数据集可能不需要长序列长度，但后面的 OpenWebText 数据你可能想变化它。尝试变化它，看对每次迭代运行时间和最终困惑度的影响。
- d_model 512。这比许多小型 Transformer 论文用的 768 维度略小，但会让事情更快。
- d_ff 1344。这大致是 (8/3)d_model 同时是 64 的倍数，对 GPU 性能好。
- RoPE theta 参数 Θ 10000。
- 层数和头数 4 层、16 头。合计这给出约 1700 万非嵌入参数，是一个相当小的 Transformer。
- 处理的总 token 数 327,680,000（你的批大小 × 总步数 × 上下文长度应大致等于这个值）。

你应做一些试错，为以下其他超参数找到好的默认值：学习率、学习率 warmup、其他 AdamW 超参数（β1、β2、ε）和权重衰减。你可以在 D. P. Kingma et al. [22] 中找到这类超参数的典型选择。

#### 7.2.2 把它们拼起来

现在你可以把一切拼起来：得到训练好的 BPE 分词器、对训练数据集分词，并在你写的训练循环中运行它。重要提示：如果你的实现正确且高效，上述超参数应在 1 块 B200 GPU 上给出约 20–30 分钟的运行时间。如果你的运行时间长得多的，请检查确保你的数据加载、检查点或验证损失代码没有拖慢运行时间，并且你的实现是正确批量的。

#### 7.2.3 调试模型架构的提示与技巧

我们强烈建议你熟悉 IDE 内置调试器（例如 VSCode/Zed），这能省下用 print 调试的时间。如果你用文本编辑器，可以用类似 ipdb 的工具。调试模型架构时其他一些好实践：
- 开发任何神经网络架构时常见第一步是对单个小批量过拟合。如果你的实现正确，你应该能快速把训练损失驱动到接近零。
- 在各模型组件设调试断点，检查中间张量的形状是否符合预期。
- 监控激活、模型权重和梯度的范数，确保它们没有爆炸或消失。

### 7.3 消融与架构修改

理解 Transformer 的最好方式是真正修改它并看它如何表现。我们现在做几个简单消融和修改。

**消融 1：层归一化**

人们常说层归一化对 Transformer 训练的稳定性很重要。但也许我们想活得刺激一点。让我们从每个 Transformer block 移除 RMSNorm，看会发生什么。

**问题 (layer_norm_ablation)：移除 RMSNorm 并训练（0.5 B200 小时）（1 分）**

从你的 Transformer 移除所有 RMSNorm 并训练。在之前最优学习率下会发生什么？你能通过用更低学习率获得稳定性吗？

交付物：移除 RMSNorm 并训练时的学习曲线，以及最优学习率的学习曲线。

交付物：关于 RMSNorm 影响的一两句话评述。

**消融 2：位置嵌入**

接下来我们将调查位置嵌入对模型性能的影响。具体地，我们将比较基础模型（带 RoPE）与完全不包含位置嵌入（NoPE）。理论上有因果掩码的仅解码器 Transformer，即我们实现的这种，可以在不显式提供位置嵌入的情况下推断相对或绝对位置信息 [Y.-H. H. Tsai et al., 2019; A. Kazemnejad et al., 2023]。我们将现在实证测试 NoPE 与 RoPE 的表现。

**问题 (no_pos_emb)：实现 NoPE（0.5 B200 小时）（1 分）**

修改你带 RoPE 的 Transformer 实现，完全移除位置嵌入信息，看会发生什么。

交付物：比较 RoPE 和 NoPE 性能的学习曲线。

**消融 3：SwiGLU 与 SiLU**

接下来，我们将遵循 N. Shazeer [20] 测试前馈网络中门控的重要性，比较 SwiGLU 前馈网络与用 SiLU 激活但无门控线性单元（GLU）的前馈网络：

```
FFN_SiLU(x) = W2 SiLU(W1 x).    (29)
```

回忆在我们的 SwiGLU 实现中，我们把内部前馈层的维度设为约 `d_ff = (8/3) d_model`（同时确保 `d_ff mod 64 = 0`，以利用 GPU 张量核心）。在这个消融基线中，你的 FFN_SiLU 实现应改为设 `d_ff = 4 × d_model`，以近似匹配默认 SwiGLU 前馈网络的参数量（后者有三个而非两个权重矩阵）。

**问题 (swiglu_ablation)：SwiGLU 与 SiLU（0.5 B200 小时）（1 分）**

交付物：比较 SwiGLU 和 SiLU 前馈网络性能的学习曲线（近似匹配参数量）。

交付物：讨论你发现的一两句话。

**低资源提示：GPU 资源有限的在线学生应在 TinyStories 上测试修改**

在作业剩余部分，我们将转向更大规模、更嘈杂的网络数据集（OpenWebText），实验架构修改并（可选）提交课程排行榜。

在 OpenWebText 上训练 LM 到流畅需要很长时间，所以我们建议 GPU 有限的在线学生继续在 TinyStories 上测试修改（用验证损失作为评估性能的指标）。

### 7.4 在 OpenWebText 上运行

现在我们将转向由网络爬取创建的更标准预训练数据集。OpenWebText [A. Gokaslan et al., 2019] 的一个小子样也以单个文本文件提供：如何访问该文件见第 1 节。

这是 OpenWebText 中的一个例子。注意文本多么真实、复杂和多样。你可能想浏览训练数据集，感受网络爬取语料库的训练数据长什么样。

**示例 (owt_example)：OWT 中的一个例子**

> Baseball Prospectus director of technology Harry Pavlidis took a risk when he hired Jonathan Judge. Pavlidis knew that, as Alan Schwarz wrote in The Numbers Game, "no corner of American culture is more precisely counted, more passionately quantified, than performances of baseball players." With a few clicks here and there, you can find out that Noah Syndergaard's fastball revolves more than 2,100 times per minute on its way to the plate, that Nelson Cruz had the game's highest average exit velocity among qualified hitters in 2016 and myriad other tidbits that seem ripped from a video game or science fiction novel. The rising ocean of data has empowered an increasingly important actor in baseball's culture: the analytical hobbyist. [...]

注意：你可能需要为这个实验重新调优学习率或批大小等超参数。

我们将训练一个在 OpenWebText 上的模型并生成文本。

**问题 (owt_generate)：在 OpenWebText 上生成文本（1 B200 小时）（1 分）**

用你的解码器和训练好的检查点，报告你的模型生成的文本。你可能需要调整解码器参数（temperature、top-p 等）以获得流畅输出。

交付物：与 TinyStories 输出相同格式的 OpenWebText LM 生成文本。这段文本的流畅度如何？为什么即使我们与 TinyStories 有相同模型和计算预算，输出质量却更差？

### 7.5 你自己的修改 + 排行榜

恭喜你走到这一步。你快完成了！现在你将尝试改进 Transformer 架构，并看你的超参数和架构如何与班上其他学生相比。

**排行榜规则**

除以下外没有限制：
- 运行时间：你的提交在 B200 上最多可运行 45 分钟。如果你用 SLURM 或 Modal，可能想在提交脚本中强制这一点。
- 数据：你只能使用我们提供的 OpenWebText 训练数据集。

否则，你可以随心所欲。

如果你想找些实现的想法，可以查看一些这些资源：
- 最先进的开源 LLM 家族，如 Llama 3 [A. Grattafiori et al., 2024] 或 Qwen 2.5 [A. Yang et al., 2024]。
- NanoGPT 速度跑仓库（github.com/KellerJordan/modded-nanogpt），社区成员在那里发布许多用于小型语言模型预训练"速度跑"的有趣修改。例如，一个可追溯到原始 Transformer 论文的常见修改是把输入和输出嵌入的权重绑定在一起（参见 A. Vaswani et al. [8]（第 3.4 节）和 A. Chowdhery et al. [16]（第 2 节））。如果你尝试权重绑定，可能需要降低嵌入/LM head 初始化的标准差。

你会在尝试完整 45 分钟运行之前，先在 OpenWebText 的小子样或 TinyStories 上测试这些。

作为注意事项，我们指出你在排行榜中发现的一些有效修改可能无法泛化到更大规模的预训练。我们将在课程的 scaling laws 部分进一步探讨这个想法。

**问题 (leaderboard)：排行榜（10 B200 小时）（6 分）**

你将在上述排行榜规则下训练一个模型，目标是在 0.75 B200 小时内最小化语言模型的验证损失。

交付物：记录的最终验证损失、一条清晰显示墙上时钟时间 x 轴小于 45 分钟的学习曲线，以及你做了什么的描述。我们期望排行榜提交至少击败 5.0 损失的朴素基线。在此提交到排行榜：github.com/stanford-cs336/assignment1-basics-leaderboard。

## 参考文献

[1] R. Eldan and Y. Li, "TinyStories: How Small Can Language Models Be and Still Speak Coherent English?." 2023.
[2] A. Gokaslan, V. Cohen, E. Pavlick, and S. Tellex, "OpenWebText corpus." 2019.
[3] R. Sennrich, B. Haddow, and A. Birch, "Neural Machine Translation of Rare Words with Subword Units," in Proc. of ACL, 2016.
[4] C. Wang, K. Cho, and J. Gu, "Neural Machine Translation with Byte-Level Subwords." 2019.
[5] P. Gage, "A new algorithm for data compression," C Users Journal, vol. 12, no. 2, pp. 23–38, Feb. 1994.
[6] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever, "Language Models are Unsupervised Multitask Learners." 2019.
[7] A. Radford, K. Narasimhan, T. Salimans, and I. Sutskever, "Improving Language Understanding by Generative Pre-Training." 2018.
[8] A. Vaswani et al., "Attention is All you Need," in Proc. of NeurIPS, 2017.
[9] T. Q. Nguyen and J. Salazar, "Transformers without Tears: Improving the Normalization of Self-Attention," in Proc. of IWSWLT, 2019.
[10] R. Xiong et al., "On Layer Normalization in the Transformer Architecture," in Proc. of ICML, 2020.
[11] J. L. Ba, J. R. Kiros, and G. E. Hinton, "Layer Normalization." 2016.
[12] H. Touvron et al., "LLaMA: Open and Efficient Foundation Language Models." 2023.
[13] B. Zhang and R. Sennrich, "Root Mean Square Layer Normalization," in Proc. of NeurIPS, 2019.
[14] A. Grattafiori et al., "The Llama 3 Herd of Models." [Online]. Available: https://arxiv.org/abs/2407.21783
[15] A. Yang et al., "Qwen2.5 Technical Report," arXiv preprint arXiv:2412.15115, 2024.
[16] A. Chowdhery et al., "PaLM: Scaling Language Modeling with Pathways." 2022.
[17] D. Hendrycks and K. Gimpel, "Bridging Nonlinearities and Stochastic Regularizers with Gaussian Error Linear Units." 2016.
[18] S. Elfwing, E. Uchibe, and K. Doya, "Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning." [Online]. Available: https://arxiv.org/abs/1702.03118
[19] Y. N. Dauphin, A. Fan, M. Auli, and D. Grangier, "Language Modeling with Gated Convolutional Networks." [Online]. Available: https://arxiv.org/abs/1612.08083
[20] N. Shazeer, "GLU Variants Improve Transformer." 2020.
[21] J. Su, Y. Lu, S. Pan, B. Wen, and Y. Liu, "RoFormer: Enhanced Transformer with Rotary Position Embedding." 2021.
[22] D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," in Proc. of ICLR, 2015.
[23] I. Loshchilov and F. Hutter, "Decoupled Weight Decay Regularization," in Proc. of ICLR, 2019.
[24] T. B. Brown et al., "Language Models are Few-Shot Learners," in Proc. of NeurIPS, 2020.
[25] J. Kaplan et al., "Scaling Laws for Neural Language Models." 2020.
[26] J. Hoffmann et al., "Training Compute-Optimal Large Language Models." 2022.
[27] A. Holtzman, J. Buys, L. Du, M. Forbes, and Y. Choi, "The Curious Case of Neural Text Degeneration," in Proc. of ICLR, 2020.
[28] Y.-H. H. Tsai, S. Bai, M. Yamada, L.-P. Morency, and R. Salakhutdinov, "Transformer Dissection: An Unified Understanding for Transformer's Attention via the Lens of Kernel," in Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), K. Inui, J. Jiang, V. Ng, and X. Wan, Eds., Hong Kong, China: Association for Computational Linguistics, Nov. 2019, pp. 4344–4353. doi: 10.18653/v1/D19-1443.
[29] A. Kazemnejad, I. Padhi, K. Natesan, P. Das, and S. Reddy, "The Impact of Positional Encoding on Length Generalization in Transformers," in Thirty-seventh Conference on Neural Information Processing Systems, 2023. [Online]. Available: https://openreview.net/forum?id=Drrl2gcjzl