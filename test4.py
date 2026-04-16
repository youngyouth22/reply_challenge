import os
from langfuse import Langfuse
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-db0e561c-7352-4f9d-a35d-179b22aa2953"
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-aea0df20-8b56-41b9-9297-95c714b1c125"
os.environ["LANGFUSE_HOST"] = "https://challenges.reply.com"
l = Langfuse()
print("TRYING root", l.auth_check())
os.environ["LANGFUSE_HOST"] = "https://challenges.reply.com/langfuse/api"
l2 = Langfuse()
print("TRYING /langfuse/api", l2.auth_check())
