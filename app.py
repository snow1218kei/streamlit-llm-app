from dotenv import load_dotenv

load_dotenv()

import streamlit as st

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


def get_llm_response(input_text: str, expert_type: str) -> str:
	"""入力テキストと専門家タイプを受け取り、LLMの回答テキストを返す。"""

	system_messages = {
		"A": "あなたは和訳（日本語への翻訳）の専門家です。\n"
		"入力文の意味・ニュアンス・文体を保ったまま自然な日本語に翻訳してください。\n"
		"固有名詞・数値・専門用語は勝手に変更しないでください。\n"
		"出力は翻訳結果のみを返してください。",
		"B": "あなたは英訳（英語への翻訳）の専門家です。\n"
		"入力文の意味・ニュアンス・文体を保ったまま自然な英語に翻訳してください。\n"
		"固有名詞・数値・専門用語は勝手に変更しないでください。\n"
		"出力は翻訳結果のみを返してください。",
	}

	system_message = system_messages.get(expert_type, system_messages["A"])

	prompt = ChatPromptTemplate.from_messages(
		[
			("system", system_message),
			("human", "{input}"),
		]
	)

	llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
	chain = prompt | llm | StrOutputParser()
	return chain.invoke({"input": input_text})


st.title("LangChain LLMアシスタント")
st.write(
	"このアプリは、入力したテキストをLangChain経由でLLMに渡し、回答を表示します。\n"
	"上のラジオボタンで『専門家の種類』を選ぶと、LLMの振る舞い（systemメッセージ）が切り替わります。\n"
	"\n"
	"操作方法：\n"
	"1) 専門家の種類を選択\n"
	"2) 入力フォームにテキストを入力\n"
	"3) 送信を押すと回答が表示されます"
)

expert_type = st.radio(
	"専門家の種類を選択",
	options=["A", "B"],
	format_func=lambda x: "A: 和訳の専門家" if x == "A" else "B: 英訳の専門家",
	horizontal=True,
)

with st.form("prompt_form"):
	input_text = st.text_area("入力フォーム（テキストを入力）", height=140)
	submitted = st.form_submit_button("送信")

if submitted:
	if not input_text.strip():
		st.warning("テキストを入力してください。")
	else:
		try:
			with st.spinner("LLMに問い合わせ中..."):
				answer = get_llm_response(input_text=input_text, expert_type=expert_type)
			st.subheader("回答")
			st.write(answer)
		except Exception as e:
			st.error(
				"LLM呼び出しに失敗しました。環境変数 `OPENAI_API_KEY` の設定を確認してください。"
			)
			st.exception(e)