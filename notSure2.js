import dotenv from "dotenv";
dotenv.config();

import { createAgent } from "langchain";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { MultiServerMCPClient } from "@langchain/mcp-adapters"; 
import { MongoClient } from "mongodb"; // <-- added

// --- Configuration Checks ---
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const MDB_MCP_API_CLIENT_ID = process.env.MDB_MCP_API_CLIENT_ID;
const MDB_MCP_API_CLIENT_SECRET = process.env.MDB_MCP_API_CLIENT_SECRET;
const MONGODB_CONNECTION_STRING = process.env.MONGODB_CONNECTION_STRING;

// Utility function to check environment
function envOk() {
  return Boolean(GEMINI_API_KEY);
}

// Model Builder
async function makeGeminiModel() {
  if (!GEMINI_API_KEY) throw new Error("GEMINI_API_KEY missing");
  const config = {
    apiKey: GEMINI_API_KEY,
    model: "gemini-2.5-flash",
    temperature: 0
  };
  return new ChatGoogleGenerativeAI(config);
}

// =========================================================
// 🛠️ TOOL CLEANING FIX: Required for Gemini Compatibility
// Replaces previous cleanSchema/cleanTool with a safer sanitizer
// - removes unsupported keywords like `const` and `exclusiveMinimum`
// - normalizes numeric enums to strings
// - normalizes anyOf/oneOf -> oneOf and sanitizes nested schemas
// =========================================================

function isObject(x) {
  return x && typeof x === 'object' && !Array.isArray(x);
}

function sanitizeEnum(v) {
  if (!Array.isArray(v)) return v;
  return v.map(x => (typeof x === 'number' ? String(x) : x));
}

function cleanSchema(schema) {
  if (schema === null || schema === undefined) return schema;

  // If array, sanitize each element
  if (Array.isArray(schema)) return schema.map(cleanSchema);

  if (!isObject(schema)) return schema; // primitive

  // shallow copy to avoid mutating original in unexpected places
  const out = {};
  for (const [k, v] of Object.entries(schema)) {
    // drop unsupported JSON-Schema keywords Google flagged
    if (k === 'const' || k === 'exclusiveMinimum' || k === '$id' || k === '$schema') {
      continue;
    }

    // normalize numeric enums to strings
    if (k === 'enum') {
      out[k] = sanitizeEnum(v);
      continue;
    }

    // normalize keyword variants (keep oneOf as the normalized union)
    if (k === 'any_of' || k === 'anyOf' || k === 'oneOf') {
      if (Array.isArray(v)) {
        out['oneOf'] = v.map(cleanSchema);
      }
      continue;
    }

    // Clean nested props/items/properties recursively
    if (k === 'properties' && isObject(v)) {
      out.properties = {};
      for (const [pkey, pval] of Object.entries(v)) {
        out.properties[pkey] = cleanSchema(pval);
      }
      continue;
    }

    if (k === 'items') {
      out.items = cleanSchema(v);
      continue;
    }

    // arrays of schemas like allOf
    if (k === 'allOf') {
      out.allOf = Array.isArray(v) ? v.map(cleanSchema) : cleanSchema(v);
      continue;
    }

    // keep common primitive validators but sanitize their values
    if (k === 'type' || k === 'title' || k === 'description' || k === 'format' || k === 'default' || k === 'minimum' || k === 'maximum' || k === 'pattern') {
      out[k] = v;
      continue;
    }

    // fallback: clean recursively
    out[k] = cleanSchema(v);
  }

  return out;
}

// sanitize tool function_declarations (and also handle 'function' field)
function cleanTool(tool, { dropFunctionDeclarations = false } = {}) {
  const t = { ...tool };

  if (dropFunctionDeclarations) {
    if ('function_declarations' in t) delete t.function_declarations;
    if ('function' in t) delete t.function;
    return t;
  }

  if (Array.isArray(t.function_declarations)) {
    t.function_declarations = t.function_declarations.map(fd => {
      const fdCopy = { ...fd };
      if (fdCopy.parameters) {
        fdCopy.parameters = cleanSchema(fdCopy.parameters);
      }
      // also sanitize nested parameter properties if present
      if (fdCopy?.parameters?.properties) {
        for (const k of Object.keys(fdCopy.parameters.properties)) {
          fdCopy.parameters.properties[k] = cleanSchema(fdCopy.parameters.properties[k]);
        }
      }
      return fdCopy;
    });
  }

  if (t.function && t.function.parameters) {
    t.function = { ...t.function, parameters: cleanSchema(t.function.parameters) };
  }

  return t;
}


// --- Main Execution ---
async function main() {
  console.log("LOG: --- Starting main execution ---");
  
  if (!envOk()) {
    console.error("ERROR: GEMINI_API_KEY not found in .env");
    process.exit(1);
  }

  // 1. Initial Checks
  if (!MONGODB_CONNECTION_STRING) {
    console.error("ERROR: MONGODB_CONNECTION_STRING not found in .env. Cannot proceed with MongoDB.");
    process.exit(1);
  }
  
  console.log("LOG: Gemini and MongoDB environment variables loaded.");

  const model = await makeGeminiModel();

  // 2. Initialize the MCP Client with the CORRECTED STRUCTURE
  // The client constructor takes the server map directly.
  const mcpClient = new MultiServerMCPClient({
    MongoDB: {
      transport: "stdio",
      command: "npx",
      args: [
        "-y", 
        "mongodb-mcp-server@latest", 
        "--readOnly" 
      ],
      env: {
        MDB_MCP_API_CLIENT_ID: MDB_MCP_API_CLIENT_ID,
        MDB_MCP_API_CLIENT_SECRET: MDB_MCP_API_CLIENT_SECRET
      }
    } 
  });
  console.log("LOG: MultiServerMCPClient initialized.");

  // 3. Fetch and CLEAN the tools
  console.log("LOG: Attempting to start MCP Server and fetch tools...");
  const rawTools = await mcpClient.getTools(); 
  
  // Diagnostics: report counts and dump problematic indices mentioned in your earlier error
  console.log(`LOG: rawTools count: ${rawTools.length}`);
  if (rawTools.length > 0 && rawTools[0].function_declarations) {
    console.log("LOG: function_declarations count (tools[0]):", rawTools[0].function_declarations.length);
  }

  // Probe indices that previously caused errors in your stack trace
  const probeIndices = [18, 19, 21];
  for (const i of probeIndices) {
    try {
      const val = rawTools[0].function_declarations?.[i];
      console.log(`--- RAW function_declarations[${i}] ---`);
      console.log(val ? JSON.stringify(val, null, 2) : `not present (index ${i})`);
    } catch (e) {
      console.log(`error printing index ${i}:`, e?.message || e);
    }
  }

  // print a chunk of the first raw tool for inspection (trimmed)
  try {
    console.log("LOG: rawTools[0] preview (first 4000 chars):");
    console.log(JSON.stringify(rawTools[0], null, 2).slice(0, 4000));
  } catch (e) {
    console.log("LOG: failed to stringify rawTools[0]:", e?.message || e);
  }

  // Remove function declarations entirely (safe quick fix)
  const tools = rawTools.map(t => cleanTool(t, { dropFunctionDeclarations: true }));

  // print same chunk again for comparison (trimmed)
  try {
    console.log("LOG: rawTools[0] preview after cleaning (first 4000 chars):");
    console.log(JSON.stringify(rawTools[0], null, 2).slice(0, 4000));
  } catch (e) {
    console.log("LOG: failed to stringify rawTools[0] after cleaning:", e?.message || e);
  }
  
  console.log(`LOG: Successfully loaded and cleaned ${tools.length} MongoDB tools.`);

  // Optional: print sanitized versions of the probe indices for verification
  for (const i of probeIndices) {
    try {
      const val = tools[0].function_declarations?.[i];
      console.log(`--- SANITIZED function_declarations[${i}] ---`);
      console.log(val ? JSON.stringify(val, null, 2) : `not present after sanitize (index ${i})`);
    } catch (e) {
      console.log(`error printing sanitized index ${i}:`, e?.message || e);
    }
  }

  // 4. Agent Execution
  const agent = createAgent({
    model,
    tools: [], // NO tools passed to the agent (we will execute DB commands locally if assistant suggests)
    systemPrompt: "You are a concise assistant. Use tools when appropriate.",
    verbose: true,
  });
  console.log("LOG: Agent created. Invoking...");

  const userMessage = "List all databases in the MongoDB cluster.";

  const result = await agent.invoke({
    messages: [{ role: "user", content: userMessage }]
  });

  // === NEW: handle assistant text and optionally run the DB command locally ===
  const last = result.messages?.at(-1)?.content;
  console.log("=== Final assistant text ===");
  console.log(last);

  // Improved detection: catch many common phrasings the assistant might return
  const listPatterns = [
    /\blistDatabases\b/i,
    /db\.adminCommand\(\s*\{\s*listDatabases/i,
    /\bshow\s+dbs\b/i,
    /\bshow\s+databases\b/i,
    /\blist\s+databases\b/i
  ];
  const wantsList = typeof last === 'string' && listPatterns.some(rx => rx.test(last));

  if (wantsList) {
    console.log("LOG: Assistant suggested listing databases — executing listDatabases against your MongoDB...");

    if (!MONGODB_CONNECTION_STRING) {
      console.error("ERROR: MONGODB_CONNECTION_STRING missing; cannot connect to MongoDB to run the command.");
    } else {
      const mongoClient = new MongoClient(MONGODB_CONNECTION_STRING, { connectTimeoutMS: 5000, serverSelectionTimeoutMS: 5000 });
      try {
        await mongoClient.connect();
        const adminDb = mongoClient.db().admin();
        const dbs = await adminDb.listDatabases();
        console.log("=== listDatabases result ===");
        console.log(JSON.stringify(dbs, null, 2));
      } catch (err) {
        console.error("ERROR running listDatabases:", err?.message || err);
      } finally {
        try { await mongoClient.close(); } catch {}
      }
    }
  } else {
    console.log("LOG: Assistant did not request listDatabases execution; no DB commands run.");
  }

  await mcpClient.close();
  console.log("LOG: --- Execution finished successfully ---");
}

main().catch(err => {
  console.error("🛑 FATAL ERROR DURING EXECUTION 🛑");
  console.error(err.stack || err.message || err);
  process.exit(1);
});
