from typing import Any, Dict, Iterator, List, Optional, Tuple

import logging
import os

from tavily import TavilyClient

from app.services.groq_service import (
    ALLGroqAPIsFailedError,
    GroqService,
    escape_curly_braces,
)
from app.services.vector_store import VectorStoreService
from config import REALTIME_CHAT_ADDENDUM

logger = logging.getLogger("J.A.R.V.I.S")


class RealtimeGroqService(GroqService):
    def __init__(self, vector_store_service: VectorStoreService):
        super().__init__(vector_store_service)
        tavily_api_key = os.getenv("TAVILY_API_KEY", "").strip()
        if tavily_api_key:
            self.tavily_client = TavilyClient(api_key=tavily_api_key)
            logger.info("Tavily search client initialized")
        else:
            self.tavily_client = None
            logger.warning("TAVILY_API_KEY not set. Realtime search will use LLM-only responses.")

    def _extract_search_query(self, question: str, chat_history: Optional[List[tuple]] = None) -> str:
        _ = chat_history
        return (question or "").strip()

    def search_tavily(self, query: str, num_results: int = 5) -> Tuple[str, Optional[Dict[str, Any]]]:
        if not query:
            return "", None

        if not self.tavily_client:
            return "", None

        try:
            response = self.tavily_client.search(
                query=query,
                search_depth="basic",
                max_results=num_results,
                include_raw_content=False,
            )
            results = response.get("results", []) or []
            ai_answer = (response.get("answer", "") or "").strip()

            payload: Dict[str, Any] = {
                "query": query,
                "answer": ai_answer,
                "results": [
                    {
                        "title": result.get("title", "No title"),
                        "content": result.get("content", "No description"),
                        "url": result.get("url", ""),
                        "score": round(float(result.get("score", 0) or 0), 2),
                    }
                    for result in results
                ],
            }

            parts = [f"=== WEB SEARCH RESULTS FOR: {query} ==="]
            if ai_answer:
                parts.append(f"AI-SYNTHESIZED ANSWER:\n{ai_answer}")

            for i, result in enumerate(payload["results"], 1):
                parts.append(
                    "\n".join(
                        [
                            f"Source {i}:",
                            f"Relevance: {result['score']}",
                            f"Title: {result['title']}",
                            f"Description: {result['content']}",
                            f"URL: {result['url']}",
                        ]
                    )
                )

            formatted = "\n\n".join(parts)
            return formatted, payload
        except Exception as e:
            logger.error(f"Error performing Tavily search: {e}", exc_info=True)
            return "", None

    def web_search(self, question: str, chat_history: Optional[List[tuple]] = None) -> Tuple[str, Optional[Dict[str, Any]]]:
        search_query = self._extract_search_query(question, chat_history)
        return self.search_tavily(search_query, num_results=7)

    def get_response(
        self,
        question: str = "",
        chat_history: Optional[List[tuple]] = None,
        key_start_indx: int = 0,
        formatted_results: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> str:
        _ = payload
        try:
            if formatted_results is None:
                formatted_results, _ = self.web_search(question, chat_history)

            extra_parts = [escape_curly_braces(formatted_results)] if formatted_results else None
            prompt, messages = self._build_prompt_and_message(
                question,
                chat_history,
                extra_system_parts=extra_parts,
                mode_addendum=REALTIME_CHAT_ADDENDUM,
            )
            return self._invoke_llm(prompt, messages, question, key_start_indx=key_start_indx)
        except ALLGroqAPIsFailedError:
            raise
        except Exception as e:
            logger.error(f"Error in realtime get_response: {e}", exc_info=True)
            raise

    def stream_response(
        self,
        question: str = "",
        chat_history: Optional[List[tuple]] = None,
        key_start_indx: int = 0,
        formatted_results: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Any]:
        try:
            if formatted_results is None:
                formatted_results, payload = self.web_search(question, chat_history)

            if payload:
                yield {"_search_result": payload}

            extra_parts = [escape_curly_braces(formatted_results)] if formatted_results else None
            prompt, messages = self._build_prompt_and_message(
                question,
                chat_history,
                extra_system_parts=extra_parts,
                mode_addendum=REALTIME_CHAT_ADDENDUM,
            )
            yield from self._stream_llm(prompt, messages, question, key_start_indx=key_start_indx)
        except ALLGroqAPIsFailedError:
            raise
        except Exception as e:
            logger.error(f"Error in realtime stream_response: {e}", exc_info=True)
            raise
