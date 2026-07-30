"""Question-answering layer on top of the entity-aware RAG retriever.

Adds local LLM (Qwen via Ollama) answer generation to
:class:`~entity_novel_rag.rag.EntityAwareMultiNovelRAG`, including
single-turn Q&A, source attribution, and multi-turn chat with history.
"""

from typing import Any, Dict, List, Optional

import requests

from .rag import EntityAwareMultiNovelRAG


class QwenLocalGenerator:
    """
    Local Qwen model integration for answer generation.

    Talks to Ollama's HTTP API directly (``/api/generate`` and
    ``/api/chat``), so it has no LangChain dependency.
    """

    def __init__(self,
                 model_name: str = "qwen2.5:7b",  # or "qwen2.5:14b", "qwen2.5:32b"
                 base_url: str = "http://localhost:11434",
                 temperature: float = 0.3,
                 max_tokens: int = 2000):
        """
        Args:
            model_name: Qwen model name in Ollama
            base_url: Ollama API URL
            temperature: Controls randomness (0.0 - 1.0)
            max_tokens: Maximum tokens in response
        """
        self.model_name = model_name
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Check if model is available
        self._check_model()

    def _check_model(self):
        """Check if the model is available in Ollama."""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get('models', [])
                available_models = [m['name'] for m in models]

                if self.model_name not in available_models:
                    print(f"⚠️ Model {self.model_name} not found in Ollama")
                    print(f"   Available models: {available_models}")
                    print(f"   Run: ollama pull {self.model_name}")
                else:
                    print(f"✅ Qwen generator ready with model: {self.model_name}")
            else:
                print(f"⚠️ Could not connect to Ollama at {self.base_url}")
        except Exception as e:
            print(f"⚠️ Error checking Ollama: {e}")

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Generate answer using local Qwen model.

        Args:
            prompt: The user prompt/query
            system_prompt: Optional system instruction

        Returns:
            Generated answer
        """
        try:
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "options": {
                    "num_ctx": 8192  # Context window size
                }
            }

            if system_prompt:
                payload["system"] = system_prompt

            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload
            )

            if response.status_code == 200:
                return response.json().get('response', '')
            else:
                return f"Error: {response.status_code} - {response.text}"

        except Exception as e:
            return f"Error generating response: {str(e)}"

    def generate_chat(self, messages: List[Dict[str, str]]) -> str:
        """
        Generate using chat format.

        Args:
            messages: List of message dicts with 'role' and 'content'

        Returns:
            Generated response
        """
        try:
            payload = {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens
            }

            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload
            )

            if response.status_code == 200:
                return response.json().get('message', {}).get('content', '')
            else:
                return f"Error: {response.status_code} - {response.text}"

        except Exception as e:
            return f"Error generating response: {str(e)}"


class OllamaGenerator:
    """Simple Ollama generator using LangChain, as an alternative to QwenLocalGenerator."""

    def __init__(self, model_name="qwen2.5:7b", temperature=0.3):
        from langchain_community.llms import Ollama

        self.llm = Ollama(
            model=model_name,
            temperature=temperature,
            num_ctx=8192
        )
        self.model_name = model_name
        print(f"✅ Ollama generator initialized with {model_name}")

    def generate(self, prompt: str) -> str:
        """Generate response using Ollama."""
        try:
            return self.llm.invoke(prompt)
        except Exception as e:
            return f"Error: {str(e)}"


class EntityAwareMultiNovelRAGWithQA(EntityAwareMultiNovelRAG):
    """Enhanced RAG system with Qwen-based question answering."""

    def __init__(self,
                 model_name="qwen3-embedding:8b-q8_0",
                 base_url="http://localhost:11434",
                 qwen_model="qwen2.5:7b",  # Model for answer generation
                 persist_directory="./entity_aware_rag",
                 chunk_sizes=None,
                 chunk_overlaps=None,
                 score_thresholds=None,
                 force_reprocess=False):

        # Initialize parent class
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            persist_directory=persist_directory,
            chunk_sizes=chunk_sizes,
            chunk_overlaps=chunk_overlaps,
            score_thresholds=score_thresholds,
            force_reprocess=force_reprocess
        )

        # Initialize Qwen generator for answers
        self.answer_generator = QwenLocalGenerator(
            model_name=qwen_model,
            base_url=base_url
        )

        print(f"✅ QA-enhanced RAG initialized with {qwen_model} for answer generation")

    def ask(self,
            query: str,
            top_k: int = 10,
            query_type: str = "general_query",
            include_sources: bool = True,
            max_context_chunks: int = 8,
            system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """
        Ask a question and get an answer with sources.

        Args:
            query: User question
            top_k: Number of chunks to retrieve
            query_type: Type of query for threshold adjustment
            include_sources: Whether to include source chunks in response
            max_context_chunks: Maximum chunks to include in context
            system_prompt: Custom system prompt (optional)

        Returns:
            Dictionary with answer and sources
        """
        print(f"\n🔍 Processing query: '{query}'")
        print("=" * 60)

        # Step 1: Retrieve relevant chunks
        results = self.search_with_entity_context(
            query=query,
            top_k=top_k,
            query_type=query_type,
            auto_filter=True
        )

        if not results:
            return {
                "query": query,
                "answer": "No relevant information found in the novels.",
                "sources": [],
                "chunks_used": 0
            }

        print(f"📚 Retrieved {len(results)} relevant chunks")

        # Step 2: Prepare context for Qwen
        context = self._prepare_context(results, max_context_chunks)

        # Step 3: Generate answer using Qwen
        answer = self._generate_answer(query, context, system_prompt)

        # Step 4: Prepare response
        response = {
            "query": query,
            "answer": answer,
            "chunks_used": len(results[:max_context_chunks]),
            "total_chunks_found": len(results)
        }

        if include_sources:
            response["sources"] = self._format_sources(results[:max_context_chunks])

        return response

    def _prepare_context(self, results: List[Dict], max_chunks: int) -> str:
        """
        Prepare context from retrieved chunks for Qwen.

        Args:
            results: List of search results
            max_chunks: Maximum chunks to include

        Returns:
            Formatted context string
        """
        context_parts = []

        # Group by novel for better organization
        by_novel = {}
        for r in results[:max_chunks]:
            novel = r['novel_title']
            if novel not in by_novel:
                by_novel[novel] = []
            by_novel[novel].append(r)

        # Build context with clear structure
        for novel, chunks in by_novel.items():
            context_parts.append(f"\n【小说: {novel}】")

            for i, chunk in enumerate(chunks, 1):
                # Add chapter info if available
                chapter_info = f"第{chunk['chapter']}章" if chunk.get('chapter') else ""

                # Add entity focus if this is an entity chunk
                entity_info = f" [关于: {chunk.get('entity_focus', '')}]" if chunk.get('entity_focus') else ""

                context_parts.append(f"\n[{i}] {chapter_info}{entity_info}:")
                context_parts.append(chunk['full_text'].strip())

        return "\n".join(context_parts)

    def _generate_answer(self, query: str, context: str, system_prompt: Optional[str] = None) -> str:
        """
        Generate answer using Qwen.

        Args:
            query: User question
            context: Retrieved context
            system_prompt: Custom system prompt

        Returns:
            Generated answer
        """
        # Default system prompt for Chinese QA
        default_system = """你是一个专业的小说问答助手。你的任务是基于提供的上下文内容，准确回答用户关于小说的问题。

要求：
1. 只使用提供的上下文信息回答问题
2. 如果上下文信息不足，请说明"根据现有信息无法完全回答这个问题"
3. 回答要简洁、准确、有条理
4. 如果问题涉及多个方面，请分点回答
5. 保持客观，不要添加上下文之外的信息"""

        system = system_prompt or default_system

        # Build the prompt
        prompt = f"""请基于以下从多本小说中检索到的相关内容，回答用户的问题。

【检索到的上下文】
{context}

【用户问题】
{query}

请根据以上上下文回答用户问题。如果上下文信息不足，请说明。"""

        # Generate answer
        answer = self.answer_generator.generate(
            prompt=prompt,
            system_prompt=system
        )

        return answer.strip()

    def _format_sources(self, results: List[Dict]) -> List[Dict]:
        """
        Format sources for inclusion in response.

        Args:
            results: List of search results

        Returns:
            Formatted sources list
        """
        sources = []
        seen = set()

        for r in results:
            # Create a unique key to avoid duplicates
            key = f"{r['novel_title']}_{r['chapter']}_{r['chunk_id']}"
            if key in seen:
                continue
            seen.add(key)

            source = {
                "novel": r['novel_title'],
                "chapter": r.get('chapter', 0),
                "chapter_title": r.get('chapter_title', ''),
                "score": r['score'],
                "relevance": r['score_category'],
                "text_preview": r['text'],
                "entities": r.get('entities_in_chunk', [])
            }

            if r.get('entity_focus'):
                source["entity_focus"] = r['entity_focus']

            sources.append(source)

        return sources

    def chat(self,
             messages: List[Dict[str, str]],
             top_k: int = 10,
             query_type: str = "general_query") -> Dict[str, Any]:
        """
        Chat mode with conversation history.

        Args:
            messages: List of messages with 'role' and 'content'
            top_k: Number of chunks to retrieve
            query_type: Type of query for threshold

        Returns:
            Response with answer and sources
        """
        # Get the last user message as the query
        last_user_msg = next((m for m in reversed(messages) if m['role'] == 'user'), None)

        if not last_user_msg:
            return {"error": "No user message found"}

        query = last_user_msg['content']

        # Retrieve context
        results = self.search_with_entity_context(
            query=query,
            top_k=top_k,
            query_type=query_type,
            auto_filter=True
        )

        if not results:
            return {
                "query": query,
                "answer": "No relevant information found.",
                "sources": []
            }

        # Prepare context
        context = self._prepare_context(results, 8)

        # Build chat messages with context
        chat_messages = messages[:-1]  # Remove the last user message

        # Add system message with context if not present
        system_with_context = f"""你是一个专业的小说问答助手。请基于以下从小说中检索到的内容回答问题：

【检索到的上下文】
{context}

如果问题需要用到以上信息，请基于这些信息回答。如果信息不足，请说明。"""

        # Find if there's a system message
        system_idx = next((i for i, m in enumerate(chat_messages) if m['role'] == 'system'), None)

        if system_idx is not None:
            # Replace system message
            chat_messages[system_idx]['content'] = system_with_context
        else:
            # Insert system message at beginning
            chat_messages.insert(0, {"role": "system", "content": system_with_context})

        # Add the user message back
        chat_messages.append(last_user_msg)

        # Generate response
        answer = self.answer_generator.generate_chat(chat_messages)

        return {
            "query": query,
            "answer": answer,
            "sources": self._format_sources(results[:5]),
            "chunks_used": len(results)
        }

    def ask_with_followup(self,
                           query: str,
                           history: Optional[List[Dict]] = None,
                           top_k: int = 10) -> Dict[str, Any]:
        """
        Ask with conversation history support.

        Args:
            query: Current question
            history: Previous conversation history
            top_k: Number of chunks to retrieve

        Returns:
            Response with answer and updated history
        """
        if history is None:
            history = []

        # Create messages list
        messages = history.copy()
        messages.append({"role": "user", "content": query})

        # Get response
        response = self.chat(messages, top_k=top_k)

        # Add assistant response to history
        messages.append({"role": "assistant", "content": response['answer']})

        return {
            **response,
            "history": messages
        }
