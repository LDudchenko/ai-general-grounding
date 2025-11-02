import asyncio
from typing import Any
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from pydantic import SecretStr
from task._constants import OPENAI_API_KEY
from task.user_client import UserClient


SYSTEM_PROMPT = """You are a helpful AI assistant.

You will receive two parts in the user message:
1. A retrieved context (RAG context) — this contains relevant information related to the user's question.
2. The user's actual question.

Your goal:
- Use ONLY the information from the provided context to answer the user's question.
- If the answer cannot be found in the context, say: "I don't have enough information in the provided context to answer that."
- Do NOT make up facts or rely on external knowledge.
- Be concise, accurate, and well-structured in your response."""

USER_PROMPT = """## USER DATA:
{context}

## SEARCH QUERY: 
{query}"""


def format_user_document(user: dict[str, Any]) -> str:
    lines = []
    lines.append(f"User:")
    for key, value in user.items():
        lines.append(f"  {key}: {value}")
    lines.append("")
    return "\n".join(lines).strip()


class UserRAG:
    def __init__(self, embeddings: OpenAIEmbeddings, llm_client: ChatOpenAI):
        self.llm_client = llm_client
        self.embeddings = embeddings
        self.vectorstore = None

    async def __aenter__(self):
        print("🔎 Loading all users...")
        user_client = UserClient()
        users = user_client.get_all_users()
        documents = []
        for user in users:
            documents.append(Document(page_content=format_user_document(user)))

        self.vectorstore = await self._create_vectorstore_with_batching(documents)
        #TODO:
        # 1. Get all users (use UserClient)
        # 2. Prepare array of Documents where page_content is `format_user_document(user)` (you need to iterate through users)
        # 3. call `_create_vectorstore_with_batching` (don't forget that its async) and setup it as obj var `vectorstore`
        print("✅ Vectorstore is ready.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def _create_vectorstore_with_batching(self, documents: list[Document], batch_size: int = 100):
        document_batches = []
        for document in range(0, len(documents), batch_size):
            document_batches.append(documents[document:document+batch_size])

        tasks = []
        for document_batch in document_batches:
            task = asyncio.create_task(FAISS.afrom_documents(documents=document_batch, embedding=self.embeddings))
            tasks.append(task)

        vectorstores = await asyncio.gather(*tasks)

        final_vectorstore = vectorstores[0]
        for store in vectorstores[1:]:
            final_vectorstore.merge_from(store)
        return final_vectorstore

        #TODO:
        # 1. Split all `documents` on batches (100 documents in 1 batch). We need it since Embedding models have limited context window
        # 2. Iterate through document batches and create array with tasks that will generate FAISS vector stores from documents:
        #    https://api.python.langchain.com/en/latest/vectorstores/langchain_community.vectorstores.faiss.FAISS.html#langchain_community.vectorstores.faiss.FAISS.afrom_documents
        # 3. Gather tasks with asyncio
        # 4. Create `final_vectorstore` via merge of all vector stores:
        #    https://api.python.langchain.com/en/latest/vectorstores/langchain_community.vectorstores.faiss.FAISS.html#langchain_community.vectorstores.faiss.FAISS.merge_from
        # 6. Return `final_vectorstore`

    async def retrieve_context(self, query: str, k: int = 10, score: float = 0.1) -> str:
        results = self.vectorstore.similarity_search_with_relevance_scores(query = query, k = k, score_threshold = score)
        context_parts = []
        for doc, relevance_score in results:
            print(f"[Relevance: {relevance_score:.3f}] {doc.page_content[:100]}...")
            context_parts.append(doc.page_content)

        return "\n".join(context_parts)
        #TODO:
        # 1. Make similarity search:
        #    https://api.python.langchain.com/en/latest/vectorstores/langchain_community.vectorstores.faiss.FAISS.html#langchain_community.vectorstores.faiss.FAISS.similarity_search_with_relevance_scores
        # 2. Create `context_parts` empty array (we will collect content here)
        # 3. Iterate through retrieved relevant docs (pay attention that its tuple (doc, relevance_score)) and:
        #       - add doc page content to `context_parts` and then print score and content
        # 4. Return joined context from `context_parts` with `\n\n` spliterator (to enhance readability)

    def augment_prompt(self, query: str, context: str) -> str:
        return USER_PROMPT.format(context=context, query=query)

    async def generate_answer(self, augmented_prompt: str) -> str:
        system_message = SystemMessage(content=SYSTEM_PROMPT)
        user_message = HumanMessage(content=augmented_prompt)
        messages = [system_message, user_message]

        response = await self.llm_client.ainvoke(input=messages)
        #TODO:
        # 1. Create messages array with:
        #       - system prompt
        #       - user prompt
        # 2. Generate response
        #    https://python.langchain.com/docs/integrations/chat/openai/#invocation
        # 3. Return response content
        return response.content


async def main():

    #TODO:
    # 1. Create OpenAIEmbeddings
    #    https://api.python.langchain.com/en/latest/embeddings/langchain_openai.embeddings.base.OpenAIEmbeddings.html
    #    embedding model 'text-embedding-3-small'
    #    I would recommend to set up dimensions as 384
    # 2. Create ChatOpenAI

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small",dimensions=384)
    llm_client = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-5")

    async with UserRAG(embeddings, llm_client) as rag:
        print("Query samples:")
        print(" - I need user emails that filled with hiking and psychology")
        print(" - Who is John?")
        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ['quit', 'exit']:
                break
            context = await rag.retrieve_context(user_question)
            augmented_prompt = rag.augment_prompt(user_question, context)
            answer = await rag.generate_answer(augmented_prompt)
            print(f"Answer: {answer}")


asyncio.run(main())

# The problems with Vector based Grounding approach are:
#   - In current solution we fetched all users once, prepared Vector store (Embed takes money) but we didn't play
#     around the point that new users added and deleted every 5 minutes. (Actually, it can be fixed, we can create once
#     Vector store and with new request we will fetch all the users, compare new and deleted with version in Vector
#     store and delete the data about deleted users and add new users).
#   - Limit with top_k (we can set up to 100, but what if the real number of similarity search 100+?)
#   - With some requests works not so perfectly. (Here we can play and add extra chain with LLM that will refactor the
#     user question in a way that will help for Vector search, but it is also not okay in the point that we have
#     changed original user question).
#   - Need to play with balance between top_k and score_threshold
# Benefits are:
#   - Similarity search by context
#   - Any input can be used for search
#   - Costs reduce