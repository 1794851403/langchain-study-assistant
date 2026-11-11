# 📚 知学小助手 · Study Assistant

> 一个基于 **LangChain** 框架开发的智能学习聊天助手，支持 **在线大模型（通义千问）** 与 **离线大模型（Ollama）** 两种运行方式，使用 Streamlit 构建聊天界面。

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="LangChain" src="https://img.shields.io/badge/LangChain-1.x-1C3C3C">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
</p>

**开源仓库地址：** https://github.com/1794851403/langchain-study-assistant

---

## 一、项目简介

「知学小助手」是一款面向学生日常学习的智能聊天应用。它基于 LangChain 框架，把大语言模型、提示词模板和对话历史串联起来，能够：

- 用简单易懂的语言解释学习中的概念；
- 陪用户练习英语对话，并指出语法错误；
- 逐行解释一段 Python / Java 代码。

应用同时支持**在线**和**离线**两种大模型，在没有网络或没有 API Key 的情况下，也可以使用本地 Ollama 模型运行。

![应用截图](assets/screenshot.png)

---

## 二、功能特性

| 功能 | 说明 |
| --- | --- |
| 💬 多轮对话 | 自动记住上下文，可以连续追问 |
| 🎭 角色切换 | 学习答疑 / 英语陪练 / 代码解释三种预设角色 |
| 🌐 在线模型 | 通过 DashScope 调用通义千问 `qwen-plus` |
| 💻 离线模型 | 通过 Ollama 调用本地 `qwen3.5:9b`，无需联网 |
| ⚡ 流式输出 | 回答逐字显示，不用等待全部生成完毕 |
| 🎛️ 参数调节 | 可调节 temperature，控制回答的严谨 / 创造性 |
| 🗑️ 一键清空 | 随时开始一段新的对话 |

---

## 三、技术栈

- **应用框架**：Python 3.10+、Streamlit
- **智能应用框架**：LangChain（`langchain-core`、`langchain-openai`、`langchain-ollama`）
- **大模型**：
  - 在线：阿里云百炼（DashScope）通义千问 `qwen-plus`
  - 离线：Ollama 本地模型 `qwen3.5:9b`
- **配置管理**：python-dotenv

### 工作原理

```mermaid
flowchart LR
    A[用户输入问题] --> B[Streamlit 聊天界面]
    B --> C["ChatPromptTemplate<br/>系统角色 + 历史对话 + 本次问题"]
    C --> D{模型来源}
    D -->|在线| E["ChatOpenAI<br/>通义千问 qwen-plus"]
    D -->|离线| F["ChatOllama<br/>qwen3.5:9b"]
    E --> G[StrOutputParser]
    F --> G
    G --> H[流式输出到页面]
    H --> I[保存到对话历史]
    I --> C
```

LangChain 在这一流程中负责：

1. **`ChatPromptTemplate`**：把「系统角色 + 历史消息 + 用户问题」组装成模型能理解的提示词；
2. **`MessagesPlaceholder`**：在提示词中预留对话历史的位置，实现多轮对话；
3. **`ChatOpenAI` / `ChatOllama`**：统一的大模型调用接口，切换模型只需换一个对象；
4. **LCEL 管道（`|`）**：用 `prompt | llm | parser` 把各步骤串成一条处理链；
5. **`StrOutputParser`**：把模型返回的消息对象转换成普通字符串。

---

## 四、快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/1794851403/langchain-study-assistant.git
cd langchain-study-assistant
```

### 2. 创建虚拟环境并安装依赖

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

打开 `.env`，填写你在 [阿里云百炼控制台](https://bailian.console.aliyun.com/) 申请的 API Key：

```env
DASHSCOPE_API_KEY=sk-你的APIKey
QWEN_MODEL=qwen-plus
OLLAMA_MODEL=qwen3.5:9b
```

> 如果只使用离线模式，可以跳过 API Key，直接使用 Ollama。

### 4. 启动应用

```bash
streamlit run app.py
```

浏览器会自动打开 `http://localhost:8501`。

---

## 五、两种模型模式

### 在线模式（通义千问）

1. 在 `.env` 中配置 `DASHSCOPE_API_KEY`；
2. 左侧选择「在线 · 通义千问」；
3. 需要保持网络连接。

### 离线模式（Ollama）

1. 安装 [Ollama](https://ollama.com/)；
2. 拉取模型并启动服务：

```bash
ollama pull qwen3.5:9b
ollama serve
```

3. 左侧选择「本地 · Ollama」。

> 离线模式完全在本机运行，不需要 API Key，也不会上传任何数据；代价是回答速度取决于电脑配置。

---

## 六、项目结构

```
langchain-study-assistant/
├── app.py               # 主程序：界面 + LangChain 调用逻辑
├── requirements.txt     # Python 依赖
├── .env.example         # 环境变量模板（复制为 .env 后填写 Key）
├── .gitignore           # 忽略虚拟环境与 .env，防止 Key 泄露
├── LICENSE              # MIT 开源协议
├── README.md            # 项目说明（本文件）
└── assets/
    └── screenshot.png   # 应用截图
```

---

## 七、核心代码解读

整条对话链只有几行代码，这是 LangChain 最大的特点——把复杂流程拆成可组合的模块：

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", ROLE_PROMPTS[role]),      # 设定助手的身份
    MessagesPlaceholder("history"),      # 插入历史对话
    ("human", "{question}"),             # 用户本次的问题
])

llm = ChatOpenAI(                        # 换成 ChatOllama 即可离线运行
    model="qwen-plus",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

chain = prompt | llm | StrOutputParser()

for chunk in chain.stream({"history": history, "question": question}):
    print(chunk, end="")                 # 流式输出
```

- `prompt | llm | parser` 是 LangChain 的 **LCEL** 写法，`|` 表示把上一步的输出交给下一步；
- `chain.stream(...)` 返回一个生成器，边生成边输出，所以页面上的回答是一个字一个字出现的；
- 对话历史保存在 `st.session_state` 中，每次提问时取最近 12 条传给模型。

---

## 八、常见问题

**Q1：提示「未配置 DASHSCOPE_API_KEY」怎么办？**

确认项目根目录存在 `.env` 文件，并且其中 `DASHSCOPE_API_KEY` 填写正确。修改后需要重新启动应用。

**Q2：离线模式提示连接失败？**

先确认 Ollama 正在运行（命令行执行 `ollama serve`），再执行 `ollama list` 查看模型是否已经拉取。

**Q3：回答速度很慢？**

在线模式取决于网络；离线模式下 `qwen3.5:9b` 需要一定的电脑配置，显存 / 内存不足时会比较慢。

**Q4：为什么要把 `.env` 加入 `.gitignore`？**

API Key 属于敏感信息，一旦提交到公开仓库可能被盗用。项目中只提交 `.env.example` 模板。

---

## 九、开源协议

本项目使用 [MIT License](LICENSE) 开源，欢迎学习和参考。

---

## 十、作者

**李振铨** · 学号 20246081 · 软件 2402

课程作业：第七章 智能应用开发
