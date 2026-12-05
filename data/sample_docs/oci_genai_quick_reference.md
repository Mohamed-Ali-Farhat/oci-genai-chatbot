# OCI Generative AI – Quick Reference (sample)

_A short study note about the Oracle services this project uses. Check the official
documentation for the latest model list, since models and regions change over time._

## What is OCI Generative AI?

OCI Generative AI is a fully managed Oracle Cloud Infrastructure service that gives access to
large language models through an API. Models can be used in on-demand mode, where you pay per use and
share Oracle-managed infrastructure, or on dedicated AI clusters, where you reserve GPU capacity for
fine-tuning and hosting.

## Chat and embedding models

Chat models generate text answers from a conversation. Families available in OCI include Meta Llama,
Cohere Command, OpenAI gpt-oss, Google Gemini and xAI Grok, depending on the region.
Embedding models turn text into vectors (lists of numbers) that capture meaning. Cohere Embed 4
(model id cohere.embed-v4.0) produces vectors of up to 1536 dimensions and is used for semantic search.

## API formats

The chat API accepts two request formats. The COHERE format is used for Cohere Command models and takes
a message, a chat history and an optional preamble. The GENERIC format is used for other model families
and takes a list of messages with roles such as SYSTEM, USER and ASSISTANT.

## Endpoints and authentication

Inference requests go to a regional endpoint such as
https://inference.generativeai.us-chicago-1.oci.oraclecloud.com.
The OCI Python SDK signs each request with an API key configured in ~/.oci/config. Every request also
names a compartment OCID, which decides who is authorized and where usage is billed.

## IAM policy

Users outside the Administrators group need a policy, for example:
allow group genai-users to use generative-ai-family in compartment my-compartment.

## What is RAG?

Retrieval-augmented generation (RAG) improves answers by first searching your own documents.
The documents are split into chunks and embedded. At question time, the question is embedded too,
the most similar chunks are retrieved by cosine similarity, and they are added to the prompt as context.
This lets the model answer from private or recent information and cite its sources, and it reduces
hallucinations without fine-tuning the model.
