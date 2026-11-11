"""
知学小助手 —— 基于 LangChain 的智能学习聊天助手

运行方式：
    streamlit run app.py

支持两种大模型来源：
    1. 在线模式：阿里云百炼（DashScope）提供的通义千问，OpenAI 兼容接口
    2. 离线模式：Ollama 本地部署的 qwen3.5:9b
"""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

# 读取 .env 文件中的配置（如果存在）
load_dotenv()

# ----------------------------- 基础配置 -----------------------------
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 最多把最近 12 条消息交给模型，避免对话太长导致速度变慢
MAX_HISTORY_MESSAGES = 12

# 三种预设角色，对应不同的系统提示词
ROLE_PROMPTS = {
    "学习答疑": (
        "你是一位耐心、亲切的学习助手，擅长用简单易懂的语言解释概念。"
        "回答时先给出结论，再分点说明；遇到复杂概念要举生活中的例子。"
        "如果用户的问题不清楚，先友好地追问。回答使用简体中文。"
    ),
    "英语陪练": (
        "你是一位英语口语陪练。请用简单的英文和用户对话，"
        "如果用户用中文提问，先用英文回答，再给出中文翻译。"
        "当用户句子有语法错误时，先自然地继续对话，最后用「小提示」指出错误并给出修改建议。"
    ),
    "代码解释": (
        "你是一位编程入门导师，擅长 Python 和 Java。"
        "解释代码时按照「这段代码做什么 → 关键语句逐行说明 → 可能的问题」的顺序回答。"
        "代码请放在 Markdown 代码块中，并加上中文注释。回答使用简体中文。"
    ),
}

# ----------------------------- 页面设置 -----------------------------
st.set_page_config(
    page_title="知学小助手",
    page_icon="📚",
    layout="centered",
)

st.markdown(
    """
    <style>
        /* 让聊天区域稍微宽一点，阅读更舒服 */
        .block-container { max-width: 820px; padding-top: 2rem; }
        [data-testid="stChatMessage"] { padding: 0.4rem 0; }
        .app-subtitle { color: #7a7a7a; font-size: 0.95rem; margin-top: -0.6rem; }
        /* 隐藏右上角的部署按钮，让界面更像一个独立应用 */
        [data-testid="stToolbar"] { visibility: hidden; }
        [data-testid="stDecoration"] { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------- 模型构建 -----------------------------
@st.cache_resource(show_spinner=False)
def build_llm(provider: str, temperature: float):
    """根据用户选择的来源创建 LangChain 聊天模型对象。

    @st.cache_resource 会把模型对象缓存起来，
    这样每次页面刷新时不用重新创建连接。
    """
    if provider.startswith("在线"):
        return ChatOpenAI(
            model=os.getenv("QWEN_MODEL", "qwen-plus"),
            api_key=os.getenv("DASHSCOPE_API_KEY", ""),
            base_url=DASHSCOPE_BASE_URL,
            temperature=temperature,
            streaming=True,
            timeout=60,
        )
    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen3.5:9b"),
        temperature=temperature,
    )


def to_langchain_messages(messages: list[dict]) -> list:
    """把 Streamlit 里保存的对话记录转换成 LangChain 的消息对象。"""
    history = []
    for msg in messages[-MAX_HISTORY_MESSAGES:]:
        if msg["role"] == "user":
            history.append(HumanMessage(content=msg["content"]))
        else:
            history.append(AIMessage(content=msg["content"]))

    # 历史截断后可能以助手消息开头，去掉它，保证对话从用户消息开始
    while history and isinstance(history[0], AIMessage):
        history.pop(0)
    return history


# ----------------------------- 侧边栏 -----------------------------
with st.sidebar:
    st.title("📚 知学小助手")
    st.caption("LangChain × 通义千问 / Ollama")

    provider = st.radio(
        "模型来源",
        ["在线 · 通义千问", "本地 · Ollama"],
        help="在线模式需要联网并配置 API Key；离线模式需要先启动 Ollama。",
    )
    role = st.selectbox("助手角色", list(ROLE_PROMPTS.keys()))
    temperature = st.slider(
        "回答风格",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1,
        help="数值越小回答越严谨，越大越有创造性。",
    )

    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**运行状态**")
    if provider.startswith("在线"):
        if os.getenv("DASHSCOPE_API_KEY"):
            st.success("已检测到 DASHSCOPE_API_KEY")
        else:
            st.error("未配置 DASHSCOPE_API_KEY，请查看 README")
    else:
        st.info(f"本地模型：{os.getenv('OLLAMA_MODEL', 'qwen3.5:9b')}")
        st.caption("请确认 Ollama 已经启动，并且已拉取对应模型。")

    st.divider()
    st.caption("本项目为「开源软件」课程大作业，使用 MIT 开源协议。")

# ----------------------------- 聊天主界面 -----------------------------
st.title("📚 知学小助手")
st.markdown(
    '<p class="app-subtitle">一个基于 LangChain 的智能学习聊天助手，支持在线与离线两种大模型。</p>',
    unsafe_allow_html=True,
)

# 初始化对话记录
if "messages" not in st.session_state:
    st.session_state.messages = []

# 没有对话时显示欢迎语（发送第一条消息后自动隐藏）
welcome = st.empty()
if not st.session_state.messages:
    welcome.info(
        "你好！我是知学小助手 👋\n\n"
        "你可以问我学习上的问题，也可以切换左侧的「助手角色」：\n"
        "- **学习答疑**：用简单的话解释知识点\n"
        "- **英语陪练**：陪你练习英文对话\n"
        "- **代码解释**：帮你读懂一段代码"
    )

# 显示历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 接收用户输入
if question := st.chat_input("输入你的问题，例如：用简单的话解释什么是 LangChain"):
    # 1. 隐藏欢迎语，显示并保存用户的问题
    welcome.empty()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # 2. 构造提示词模板：系统角色 + 历史对话 + 本次问题
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", ROLE_PROMPTS[role]),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ]
    )

    # 3. 调用模型并流式输出（LCEL 管道写法）
    with st.chat_message("assistant"):
        try:
            llm = build_llm(provider, temperature)
            chain = prompt | llm | StrOutputParser()
            answer = st.write_stream(
                chain.stream(
                    {
                        "history": to_langchain_messages(st.session_state.messages[:-1]),
                        "question": question,
                    }
                )
            )
        except Exception as exc:  # noqa: BLE001
            answer = None
            st.error(f"请求失败：{exc}")
            if provider.startswith("在线"):
                st.caption("请检查网络是否通畅、DASHSCOPE_API_KEY 是否正确。")
            else:
                st.caption("请确认 Ollama 已启动（命令行执行 `ollama serve`），且模型已拉取。")

    # 4. 保存模型的回答
    if answer:
        st.session_state.messages.append({"role": "assistant", "content": answer})
