import { Langfuse } from 'langfuse';

const l_eu = new Langfuse({
  publicKey: "pk-lf-db0e561c-7352-4f9d-a35d-179b22aa2953",
  secretKey: "sk-lf-aea0df20-8b56-41b9-9297-95c714b1c125",
  baseUrl: "https://cloud.langfuse.com"
});

const l_us = new Langfuse({
  publicKey: "pk-lf-db0e561c-7352-4f9d-a35d-179b22aa2953",
  secretKey: "sk-lf-aea0df20-8b56-41b9-9297-95c714b1c125",
  baseUrl: "https://us.cloud.langfuse.com"
});

async function test(name, client) {
  try {
     console.log("Testing " + name);
     // auth check is not directly exposed in simple wrapper, we'll try to fetch traces
     const res = await client.fetchTraces({ limit: 1 });
     console.log(name + " SUCCESS");
  } catch(e) {
     console.log(name + " FAIL: " + e.message);
  }
}

async function main() {
  await test("EU", l_eu);
  await test("US", l_us);
}
main();
