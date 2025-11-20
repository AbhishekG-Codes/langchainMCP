import dotenv from "dotenv";
dotenv.config();

import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { MultiServerMCPClient } from "@langchain/mcp-adapters";

const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const MDB_MCP_API_CLIENT_ID = process.env.MDB_MCP_API_CLIENT_ID;
const MDB_MCP_API_CLIENT_SECRET = process.env.MDB_MCP_API_CLIENT_SECRET;
const MONGODB_CONNECTION_STRING = process.env.MONGODB_CONNECTION_STRING;

function extractJSON(text) {
    const fence = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
    if (fence) {
        try {
            return JSON.parse(fence[1]);
        } catch (_) { }
    }

    const obj = text.match(/\{[\s\S]*\}/);
    if (obj) {
        try {
            return JSON.parse(obj[0]);
        } catch (_) { }
    }

    return null;
}

function cleanSchema(schema) {
    if (!schema || typeof schema !== 'object') {
        return schema;
    }

    const cleaned = {
        type: schema.type || 'object',
        properties: {},
        required: Array.isArray(schema.required) ? schema.required : [],
        description: schema.description,
    };

    if (schema.properties) {
        for (const key in schema.properties) {
            if (schema.properties.hasOwnProperty(key)) {
                const prop = schema.properties[key];
                
                const cleanedProp = {
                    type: prop.type,
                    description: prop.description,
                };

                if (prop.properties) {
                    cleanedProp.properties = cleanSchema(prop).properties;
                    cleanedProp.required = cleanSchema(prop).required;
                } else if (prop.items) {
                    cleanedProp.items = cleanSchema(prop.items);
                }
                
                if (Array.isArray(prop.enum)) {
                    cleanedProp.enum = prop.enum.filter(item => typeof item === prop.type);
                }

                cleaned.properties[key] = cleanedProp;
            }
        }
    }
    return cleaned;
}

async function main() {
    console.log("LOG: --- Starting MCP Client Connection ---");

    const mcpClient = new MultiServerMCPClient({
        MongoDB: {
            transport: "stdio",
            command: "npx",
            args: ["-y", "mongodb-mcp-server@latest", "--disableAtlasLocal"],
            env: { MDB_MCP_API_CLIENT_ID, MDB_MCP_API_CLIENT_SECRET },
        },
    });

    try {
        const rawTools = await mcpClient.getTools();
        console.log("Fetched tools:", rawTools.map(t => t.name));

        const simplifiedTools = rawTools.map(t => {
            const cleanedSchema = cleanSchema(t.schema);

            const toolDefinition = {
                name: t.name,
                description: t.description || t.lc_kwargs?.description || '',
                schema: cleanedSchema,
                originalTool: t,
            };
            
            return toolDefinition;
        });

        const connectTool = rawTools.find(t => t.name === "connect");
        if (connectTool) {
            await connectTool.invoke({ connectionString: MONGODB_CONNECTION_STRING });
            console.log("Connected via connectTool.invoke()");
        }

        const userInput = "List all the databases";
        // const userInput = "List all the collections inside sample_mflix";


        const prompt = `
You are a tool selector.

You are given a list of tools from a MongoDB MCP server.

USER REQUEST:
"${userInput}"

TASK:
1. Choose exactly ONE tool that best matches the user request.
2. Respond with ONLY the tool name and if any arguments required in json format, nothing else and before sending response check for tools name. 
        example: { "tool_name":"list-databases", "arguments":{} }
`;
        
        const model = new ChatGoogleGenerativeAI({
            apiKey: GEMINI_API_KEY,
            model: "gemini-2.5-flash",
            temperature: 0,
        }).bindTools(simplifiedTools);

        const aiResponse = await model.invoke(prompt);

        const jsonData = extractJSON(aiResponse.content);

        console.log("Gemini chose tool:", jsonData);

        if (!jsonData || !jsonData.tool_name) {
            console.log("Model did not output a tool call in the expected format. Response:", aiResponse.content);
            return;
        }

        const chosenToolWrapper = simplifiedTools.find(t => t.name === jsonData.tool_name);

        if (!chosenToolWrapper || !chosenToolWrapper.originalTool) {
            throw new Error(`Tool not found or original tool missing for name: ${jsonData.tool_name}`);
        }

        const chosenTool = chosenToolWrapper.originalTool; 
        
        const toolArgs = jsonData.arguments || {}; 

        const toolResult = await chosenTool.invoke(toolArgs); 
        console.log("Tool result:", toolResult);
    } catch (err) {
        console.error("ERROR:", err);
    } finally {
        await mcpClient.close();
        console.log("LOG: --- Execution finished ---");
    }
}

main().catch(err => {
    console.error("FATAL:", err);
    process.exit(1);
});