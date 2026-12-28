import {createServer} from 'node:http';
import {getLlama, LlamaChatSession, LlamaLogLevel} from 'node-llama-cpp';

const llama = await getLlama({gpu: false, logLevel: LlamaLogLevel.error});
const model = await llama.loadModel({modelPath: process.argv[2]});
const context = await model.createContext({contextSize: 2048, threads: 4});
const session = new LlamaChatSession({
  contextSequence: context.getSequence(),
  systemPrompt: 'You implement tiny Python functions. Return only the requested function, with no imports, annotations, helper functions or explanatory prose.'
});
let busy = false;
// Send a JSON response with the given HTTP status.
function send(response, status, data) {
  response.writeHead(status, {'Content-Type': 'application/json'}).end(JSON.stringify(data));
}
// Handle requests: GET /healthz reports status, POST /draft returns model-written code.
// Only one draft runs at a time, and chat history is cleared before each one.
createServer(async (request, response) => {
  if (request.method === 'GET' && request.url === '/healthz') return send(response, 200, {status:'ok'});
  if (request.method !== 'POST' || request.url !== '/draft') return send(response, 404, {error:'unknown endpoint'});
  if (busy) return send(response, 503, {error:'model busy'});
  busy = true;
  try {
    let text = '';
    for await (const chunk of request) {
      text += chunk;
      if (text.length > 4096) return send(response, 413, {error:'prompt too large'});
    }
    const {prompt} = JSON.parse(text);
    if (typeof prompt !== 'string') return send(response, 422, {error:'prompt required'});
    session.resetChatHistory();
    const started = performance.now();
    const source = await session.prompt(prompt, {temperature:0, maxTokens:200});
    return send(response, 200, {source, generation_ms:Math.round(performance.now()-started),
      prompt_tokens:model.tokenize(prompt).length, output_tokens:model.tokenize(source).length});
  } catch (error) {
    process.stderr.write(String(error)+'\n');
    return send(response, 502, {error:'generation unavailable'});
  } finally {
    busy = false;
  }
}).listen(Number(process.env.DELIVERY_MODEL_PORT || 18328),'127.0.0.1');
