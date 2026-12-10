import json
import logging
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
import uvicorn
import backend as b

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title='Self-Correcting Multi-Agent AI')
app.mount('/static', StaticFiles(directory=BASE_DIR / 'static'), name='static')
templates = Jinja2Templates(directory=BASE_DIR / 'templates')

class WorkflowRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=10000)

@app.get('/', response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request=request, name='index.html', context={'runtime': b.get_runtime_info()})

@app.get('/api/runtime')
def runtime_info():
    return b.get_runtime_info()

@app.get('/api/health')
def health():
    return {'status': 'healthy'}

def error_message(exc):
    status = getattr(exc, 'status_code', None)
    if status == 403: return 'DigitalOcean denied access. Check Model Access Key and router permissions.'
    if status == 401: return 'DigitalOcean authentication failed. Check your access key.'
    if status == 429: return 'Inference rate limit reached. Try again later.'
    if 'timeout' in type(exc).__name__.lower(): return 'Inference request timed out.'
    if isinstance(exc, ValueError): return 'Workflow validation failed. Check the reviewer JSON and backend logs.'
    return 'Workflow failed. Check the server logs for details.'

@app.post('/api/run')
def run(payload: WorkflowRequest):
    topic = payload.topic.strip()
    if not topic: raise HTTPException(400, 'Topic cannot be empty.')
    try: return b.run_workflow(topic)
    except Exception as exc:
        logger.error('Workflow failed: %s', type(exc).__name__)
        raise HTTPException(502, error_message(exc)) from exc

def sse(event, data):
    return f'event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'

def stream_workflow(topic):
    start = time.perf_counter()
    state = {'topic': topic, 'draft': '', 'feedback': '', 'decision': '', 'score': 0, 'revision_instructions': '', 'revision_count': 0}
    events = []
    try:
        info = b.get_runtime_info()
        yield sse('start', {'topic': topic, **info})
        yield sse('active', {'agent': 'writer'})
        for update in b.graph.stream(state.copy(), stream_mode='updates', config={'recursion_limit': max(25, 3*b.MAX_REVISIONS+10)}):
            for node, values in update.items():
                if not isinstance(values, dict): continue
                state.update(values)
                event = {'step': len(events)+1, 'agent': node, 'draft': values.get('draft',''), 'decision': values.get('decision','') if node=='reviewer' else '', 'score': values.get('score') if node=='reviewer' else None, 'feedback': values.get('feedback',''), 'revision_instructions': values.get('revision_instructions',''), 'revision_count': state['revision_count'], 'model': info.get(f'{node}_model'), 'elapsed_time': round(time.perf_counter()-start,2)}
                events.append(event)
                yield sse('agent', event)
                if node == 'writer': yield sse('active', {'agent':'reviewer'})
                elif node == 'reviser': yield sse('active', {'agent':'writer'})
                elif node == 'reviewer' and b.route_review(state) == 'reviser': yield sse('active', {'agent':'reviser'})
        approved = state['decision']=='PASS' and state['score']>=b.MIN_REVIEW_SCORE
        reason = 'quality_threshold_reached' if approved else 'maximum_revisions_reached' if state['revision_count']>=b.MAX_REVISIONS else 'workflow_completed'
        yield sse('complete', {**info, 'topic':topic, 'events':events, 'final_answer':state['draft'], 'final_decision':state['decision'], 'final_score':state['score'], 'final_feedback':state['feedback'], 'approved':approved, 'revision_count':state['revision_count'], 'termination_reason':reason, 'total_agent_calls':len(events), 'execution_time':round(time.perf_counter()-start,2)})
    except Exception as exc:
        logger.error('Streaming workflow failed: %s', type(exc).__name__)
        yield sse('failure', {'message':error_message(exc)})

@app.post('/api/stream')
def stream(payload: WorkflowRequest):
    topic = payload.topic.strip()
    if not topic: raise HTTPException(400, 'Topic cannot be empty.')
    return StreamingResponse(stream_workflow(topic), media_type='text/event-stream', headers={'Cache-Control':'no-cache, no-transform','X-Accel-Buffering':'no'})

if __name__ == '__main__':
    uvicorn.run('app:app', host='127.0.0.1', port=8000, reload=True)
