from __future__ import annotations
import os, tempfile, time, glob, csv, io, json, zipfile, base64, uuid
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates
from vision import Detection, Detector, draw_analysis, draw_pitch, homography, offside_decision, project_players, read_jersey_number, team_colors

st.set_page_config(page_title="Pitch Vision · CV Lab", page_icon="⚽", layout="wide", initial_sidebar_state="expanded")
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:Manrope,sans-serif}.stApp{background:radial-gradient(ellipse at 68% -15%,#1a3021 0,transparent 44%),#0b100e}.block-container{padding-top:1.7rem;max-width:1500px}.eyebrow{font:500 11px 'DM Mono';letter-spacing:.18em;color:#b8ff5c;text-transform:uppercase}.hero{font-size:clamp(38px,5vw,70px);line-height:.98;font-weight:800;letter-spacing:-.065em;margin:.45rem 0 1rem}.muted{color:#9ba79e}.tag{display:inline-block;padding:5px 9px;border:1px solid #354537;border-radius:5px;font:11px 'DM Mono';color:#c6d5c9}div[data-testid="stSidebar"]{background:#0e1511;border-right:1px solid #202a23}
</style>''', unsafe_allow_html=True)

def open_source(upload, url, loaded_path=None):
    if upload is not None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(upload.name).suffix or '.mp4')
        tmp.write(upload.getbuffer()); tmp.close()
        return cv2.VideoCapture(tmp.name), tmp.name
    if loaded_path and os.path.exists(loaded_path): return cv2.VideoCapture(loaded_path), None
    if url.strip(): return cv2.VideoCapture(url.strip()), None
    return None, None

def clean_url(value):
    value=(value or '').strip().replace('\\:',':').replace('\\.','.')
    if value and '://' not in value and not value.startswith(('rtsp:','rtmp:','udp:')):
        value='https://'+value
    return value

def is_direct_stream_url(value):
    parsed=urlparse(clean_url(value)); scheme=parsed.scheme.lower(); suffix=Path(parsed.path).suffix.lower()
    if scheme in ('rtsp','rtsps','rtmp','udp'): return True
    return suffix in {'.mp4','.m4v','.mov','.webm','.avi','.mkv','.m3u8','.mpd'}

def preview_source(upload, url, loaded_path=None):
    cap, path = open_source(upload, url, loaded_path)
    if cap is None or not cap.isOpened():
        if path and os.path.exists(path): os.unlink(path)
        return None
    ok, frame = cap.read(); cap.release()
    if path and os.path.exists(path): os.unlink(path)
    return frame if ok else None

def media_details(upload, loaded_path=None):
    temp=None; path=loaded_path
    try:
        if upload is not None:
            temp=tempfile.NamedTemporaryFile(delete=False,suffix=Path(upload.name).suffix or '.mp4')
            temp.write(upload.getbuffer()); temp.close(); path=temp.name
        if not path or not os.path.exists(path): return {}
        cap=cv2.VideoCapture(path)
        info={'fps':cap.get(cv2.CAP_PROP_FPS),'frames':int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
              'width':int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),'height':int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
        cap.release()
        info['duration']=info['frames']/info['fps'] if info['fps'] and info['fps']>0 else None
        info['size_mb']=os.path.getsize(path)/1024**2
        return info
    finally:
        if temp and os.path.exists(temp.name): os.unlink(temp.name)

def detections_from_rows(rows):
    result=[]
    for row in rows:
        team=int(row['team']) if row.get('team') not in ('',None) else -1
        px=row.get('map_x',row.get('pitch_x_m')); py=row.get('map_y',row.get('pitch_y_m'))
        pitch_xy=(float(px),float(py)) if px not in ('',None) and py not in ('',None) else None
        track_id=int(row['track_id']) if row.get('track_id') not in ('',None) else None
        box=tuple(int(row[k]) for k in ('bbox_x1','bbox_y1','bbox_x2','bbox_y2'))
        result.append(Detection(box,float(row['confidence']),row['kind'],team,pitch_xy,track_id))
    return result

def csv_text(rows):
    if not rows: return ''
    data=io.StringIO(); writer=csv.DictWriter(data,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return data.getvalue()

def load_frame(path, frame_number, fallback_path):
    source=path if path and os.path.exists(path) else fallback_path
    if not source or not os.path.exists(source): return None
    cap=cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,int(frame_number)-1)); ok,frame=cap.read(); cap.release()
    return frame if ok else None

def draw_position_heatmap(rows, player_id=None, team=None):
    samples=[]
    for row in rows:
        if player_id is not None and str(row.get('track_id')) != str(player_id): continue
        if team is not None and str(row.get('team')) != str(team): continue
        if row.get('pitch_x_m') not in ('',None) and row.get('pitch_y_m') not in ('',None):
            samples.append((float(row['pitch_x_m']),float(row['pitch_y_m'])))
    if len(samples)<3: return None
    hist,_,_=np.histogram2d([p[1] for p in samples],[p[0] for p in samples],bins=(68,105),range=((0,68),(0,105)))
    heat=cv2.GaussianBlur(hist.astype(np.float32),(0,0),2.2); heat=cv2.normalize(heat,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    heat=cv2.resize(heat,(840,544),interpolation=cv2.INTER_CUBIC)
    color=cv2.applyColorMap(heat,cv2.COLORMAP_TURBO); base=np.zeros_like(color); base[:]=(30,93,49)
    mask=heat>4; blended=cv2.addWeighted(color,.70,base,.30,0); base[mask]=blended[mask]
    sx,sy=8,8; h,w=544,840
    cv2.rectangle(base,(1,1),(w-2,h-2),(225,235,220),2); cv2.line(base,(w//2,1),(w//2,h-2),(225,235,220),1)
    cv2.ellipse(base,(w//2,h//2),(int(9.15*sx),int(9.15*sy)),0,0,360,(225,235,220),1)
    return base

def mean_latency(rows):
    vals=list({int(x['frame']):float(x['inference_ms']) for x in rows if x.get('inference_ms') not in ('',None)}.values())
    return (float(np.mean(vals)),float(np.percentile(vals,95))) if vals else (None,None)

def draw_classical_views(frame):
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    grass=cv2.inRange(hsv,np.array([28,35,25],np.uint8),np.array([100,255,255],np.uint8))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    grass=cv2.morphologyEx(grass,cv2.MORPH_OPEN,kernel); grass=cv2.morphologyEx(grass,cv2.MORPH_CLOSE,kernel)
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); edges=cv2.Canny(gray,60,160)
    lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=70,minLineLength=45,maxLineGap=18)
    overlay=frame.copy(); count=0
    if lines is not None:
        segments=np.asarray(lines).reshape(-1,4)
        count=len(segments)
        for x1,y1,x2,y2 in segments: cv2.line(overlay,(int(x1),int(y1)),(int(x2),int(y2)),(0,240,255),2,cv2.LINE_AA)
    return grass,edges,overlay,count

def video_player(path, fps):
    if not path or not os.path.exists(path):
        st.info('Load or analyze a video to enable playback controls.'); return
    ext=Path(path).suffix.lower()
    mime={'.mp4':'video/mp4','.webm':'video/webm','.mov':'video/quicktime'}.get(ext)
    if os.path.getsize(path) <= 60_000_000 and mime:
        with open(path,'rb') as video_file: encoded=base64.b64encode(video_file.read()).decode('ascii')
        html=f'''<div style="background:#0b100e;padding:8px;border-radius:12px;color:#f2f4f2;font:14px sans-serif">
<video id="pv" controls style="width:100%;max-height:65vh;background:#000" src="data:{mime};base64,{encoded}"></video>
<div style="display:flex;gap:8px;align-items:center;padding-top:8px"><button onclick="document.getElementById('pv').currentTime=Math.max(0,document.getElementById('pv').currentTime-1/{max(float(fps),.1)})">◀ 1 frame</button><button onclick="document.getElementById('pv').currentTime=Math.min(document.getElementById('pv').duration,document.getElementById('pv').currentTime+1/{max(float(fps),.1)})">1 frame ▶</button><label>Speed <select onchange="document.getElementById('pv').playbackRate=this.value"><option>0.5</option><option selected>1</option><option>1.5</option><option>2</option></select>×</label></div></div>'''
        components.html(html,height=590,scrolling=False)
    else:
        st.video(path); st.caption('Large file: using the native player. Select a frame with the analyzed-frame control to inspect exact detections.')

def possession_by_frame(rows):
    labels={}; counts=Counter()
    grouped=defaultdict(list)
    for row in rows: grouped[int(row['frame'])].append(row)
    for frame,items in grouped.items():
        balls=[x for x in items if x['kind']=='ball' and x.get('pitch_x_m') not in ('',None)]
        players=[x for x in items if x['kind']=='player' and x.get('pitch_x_m') not in ('',None) and x.get('team') not in ('',None)]
        if not balls or not players: labels[frame]='Unknown'; counts['Unknown']+=1; continue
        ball=balls[0]; bx,by=float(ball['pitch_x_m']),float(ball['pitch_y_m'])
        near=sorted((float(np.hypot(float(p['pitch_x_m'])-bx,float(p['pitch_y_m'])-by)),int(p['team'])) for p in players)
        if near[0][0]>2.5: label='Unknown'
        elif len(near)>1 and near[1][0]-near[0][0]<.5 and near[1][1]!=near[0][1]: label='Contested'
        else: label=f'Team {near[0][1]+1}'
        labels[frame]=label; counts[label]+=1
    total=max(1,sum(counts.values()))
    return labels,counts,{k:round(v/total*100,1) for k,v in counts.items()}

def team_network_pitch(detections, decision, direction, player_stats, confirmed_passes, history=None):
    canvas=draw_pitch(detections,decision,direction,history)
    centers={}
    for p in player_stats:
        pid=p['Track ID']; obs=[x for x in st.session_state.last_result['records'] if x.get('track_id') not in ('',None) and int(x['track_id'])==pid and x.get('map_x') not in ('',None)]
        if obs: centers[pid]=(int(np.mean([float(x['map_x']) for x in obs])*8),int(np.mean([float(x['map_y']) for x in obs])*8))
    for event in confirmed_passes:
        if event['from'] in centers and event['to'] in centers:
            cv2.arrowedLine(canvas,centers[event['from']],centers[event['to']],(230,230,40),2,tipLength=.12)
    return canvas

st.markdown('<div class="eyebrow">COMPUTER VISION · FOOTBALL ANALYTICS</div><div class="hero">Read the line.<br><span style="color:#b8ff5c">See the pitch.</span></div><p class="muted">Pitch Vision combines player detection, team color clustering and planar geometry to visualize offside candidates.</p>', unsafe_allow_html=True)
with st.sidebar:
    st.markdown('### ⚽ Pitch Vision'); st.caption('ANALYSIS CONTROLS')
    dashboard=st.radio('Dashboard',['Home','Video analysis','Tactical pitch','Offside analysis','Player analytics','Team analytics','Ball analytics','Camera & performance','Classical view','Evaluation','Export'],key='dashboard')
    st.divider()
    mode = st.radio('Video source', ['Upload video', 'Video link (YouTube / public URL)', 'Auto-detect link (webpage or stream)'], label_visibility='collapsed')
    upload = st.file_uploader('Choose a clip', type=['mp4','mov','avi','mkv','webm']) if mode == 'Upload video' else None
    if mode == 'Video link (YouTube / public URL)': url=st.text_input('Paste a video page or direct video URL',placeholder='YouTube, public video page, or MP4/HLS URL')
    elif mode == 'Auto-detect link (webpage or stream)': url=st.text_input('Paste a browser URL or direct stream',placeholder='Match page, YouTube, MP4, HLS (.m3u8), or RTSP URL')
    else: url=''
    url=clean_url(url)
    direct_url=bool(url) and mode=='Auto-detect link (webpage or stream)' and is_direct_stream_url(url)
    page_url=bool(url) and (mode=='Video link (YouTube / public URL)' or (mode=='Auto-detect link (webpage or stream)' and not direct_url))
    loaded_path = st.session_state.get('loaded_link_path') if st.session_state.get('loaded_link_url') == url else None
    if page_url:
        if st.button('⬇  Detect and load video from page', use_container_width=True):
            try:
                from yt_dlp import YoutubeDL
                with tempfile.TemporaryDirectory(prefix='pitchvision_link_') as folder:
                    opts = {'format':'best[ext=mp4]/best','outtmpl':os.path.join(folder,'%(title).80s.%(ext)s'),
                            'noplaylist':True,'quiet':True,'no_warnings':True,'max_filesize':2_000_000_000}
                    with st.spinner('Loading video link…'):
                        with YoutubeDL(opts) as ydl: ydl.download([url])
                        files = [p for p in glob.glob(os.path.join(folder,'*')) if os.path.isfile(p)]
                        if not files: raise RuntimeError('The link did not produce a downloadable video file.')
                        target = tempfile.NamedTemporaryFile(delete=False,suffix=Path(files[0]).suffix or '.mp4')
                        target.close()
                        with open(files[0],'rb') as src, open(target.name,'wb') as dst:
                            while True:
                                chunk=src.read(1024*1024)
                                if not chunk: break
                                dst.write(chunk)
                st.session_state.loaded_link_path=target.name; st.session_state.loaded_link_url=url
                st.success('Video loaded. Calibrate the pitch and start analysis below.')
                st.rerun()
            except Exception as e:
                host=urlparse(url).hostname or ''
                if host.endswith('score808live.tv') and 'how-to-use-score808live-tv-for-fast-football-scores-stats' in url:
                    st.error('This Score808 link is a written how-to/scores article, not a match video or stream. Open a match page that actually plays video, paste its direct stream URL, or upload a recording.')
                else: st.error(f'No downloadable video stream was found at this page: {e}. Article, score, and statistics pages without playable video cannot be analyzed.')
    if direct_url: st.caption('Direct video/HLS/RTSP detected. This source will be captured as a stream; browser pages are loaded through the video-link extractor.')
    else: st.caption('Paste browser-page links for automatic video extraction. If the page contains only text/scores and no playable match video, upload a recording or use the actual video/stream URL.')
    st.divider(); model_name = st.text_input('YOLO model', value='yolo11n.pt', help='First run may download model weights.')
    conf = st.slider('Detection confidence', .10, .80, .30, .05); stride = st.slider('Analyze every Nth frame', 1, 12, 3)
    playback_speed = st.select_slider('Analysis playback speed',options=[0.5,1.0,1.5,2.0],value=1.0,help='Paces frame reading toward this rate when inference is faster; actual speed depends on model performance.')
    live_seconds = st.slider('Stream capture window (seconds)', 5, 120, 30, 5) if direct_url else None
    jersey_ocr = st.checkbox('Try shirt-number OCR (best effort)', value=False, help='Requires the Tesseract OCR application installed separately; results need manual verification.')
    tesseract_path = st.text_input('Tesseract executable path (optional)',help='Use this if Tesseract is installed but not on PATH.') if jersey_ocr else ''
    attacking = st.selectbox('Attacking team cluster', ['Team 1','Team 2']); direction_label = st.selectbox('Attack direction in image', ['Left → right','Right → left'])
    ready = (upload is not None) if mode == 'Upload video' else (bool(loaded_path) if page_url else direct_url)
    analyze = st.button('▶  Analyze video', type='primary', use_container_width=True,disabled=not ready)

source_key=f'{mode}|{url}|{upload.name if upload is not None else ""}|{upload.size if upload is not None else ""}'
previous_source=st.session_state.get('active_source_key')
if previous_source is not None and previous_source!=source_key:
    st.session_state.pop('last_result',None); st.session_state.pop('pitch_image',None)
    st.session_state.calibration=[]
st.session_state.active_source_key=source_key

preview = preview_source(upload, url if direct_url else '', loaded_path) if upload is not None or loaded_path or direct_url else None
if dashboard=='Home':
    st.markdown('#### 01 / Calibrate the pitch')
    st.caption('Click visible pitch corners in order: top-left, top-right, bottom-right, bottom-left. This defines the image-to-pitch homography.')
    if preview is None:
        st.info('Add an uploaded clip or direct stream URL to start. For best calibration, use a wide view where all four pitch corners are visible.')
    else:
        rgb=cv2.cvtColor(preview,cv2.COLOR_BGR2RGB); h,w=rgb.shape[:2]; sw=min(w,1000); sh=int(h*sw/w); shown=cv2.resize(rgb,(sw,sh))
        if 'calibration' not in st.session_state: st.session_state.calibration=[]
        c, im=st.columns([.3,.7])
        with c:
            st.markdown('**Image-space corner points**')
            for i,p in enumerate(st.session_state.calibration): st.write(f'{i+1}. `{p[0]:.0f}, {p[1]:.0f}`')
            if st.button('Clear calibration points'):
                st.session_state.calibration=[]; st.session_state.pop('pitch_image',None); st.rerun()
            st.markdown("<span class='tag'>4 points required for metric pitch map</span>",unsafe_allow_html=True)
            st.caption('If four corners are not visible, PitchVision still draws an approximate image-space 2D map and line. It is not measured in metres and cannot apply the halfway-line rule.')
        with im:
            click=streamlit_image_coordinates(Image.fromarray(shown),key='pitch_image',width=sw)
            if click and len(st.session_state.calibration)<4:
                p=(click['x']*w/sw,click['y']*h/sh); old=st.session_state.calibration[-1] if st.session_state.calibration else None
                if old is None or np.linalg.norm(np.asarray(p)-old)>5: st.session_state.calibration.append(p); st.rerun()
matrix=homography(st.session_state.get('calibration',[]))

if dashboard=='Home':
    st.markdown('#### Home / Match setup')
    if preview is not None:
        hh,ww=preview.shape[:2]
        hsv_preview=cv2.cvtColor(preview,cv2.COLOR_BGR2HSV)
        green_ratio=float(np.mean(cv2.inRange(hsv_preview,np.array([28,35,25],np.uint8),np.array([100,255,255],np.uint8))>0))
        a,b,c,d=st.columns(4); a.metric('Frame size',f'{ww} × {hh}'); b.metric('Green-region ratio',f'{green_ratio:.0%}')
        c.metric('Pitch corners',f'{len(st.session_state.get("calibration",[]))}/4'); d.metric('Metric mapping','Ready' if matrix is not None else 'Needs calibration')
        info=media_details(upload,loaded_path)
        if info:
            i1,i2,i3,i4=st.columns(4); i1.metric('Clip duration',f"{info['duration']:.1f} s" if info.get('duration') else 'Unknown'); i2.metric('Nominal FPS',f"{info['fps']:.1f}" if info.get('fps') else 'Unknown'); i3.metric('Source frames',f"{info['frames']:,}"); i4.metric('File size',f"{info['size_mb']:.1f} MB")
        checks=[]
        checks.append(('Resolution',ww>=640 and hh>=360,'Aim for at least 640 × 360.'))
        checks.append(('Field visibility',green_ratio>=.18,'A wide view with visible grass and pitch markings works best.'))
        checks.append(('Calibration',matrix is not None,'Click four corners in order for pitch metres and offside geometry.'))
        st.markdown('**Clip quality checklist**')
        for title,ok,hint in checks: st.write(('✅ ' if ok else '⚠️ ')+title+' — '+('looks usable' if ok else hint))
        if upload is not None: st.write('Selected file:',upload.name)
        elif loaded_path: st.write('Loaded video link:',url)
        else: st.write('Direct stream:',url)
        if 'last_result' in st.session_state and st.session_state.last_result.get('records'):
            prior=st.session_state.last_result; pr=prior['records']; pf=max(int(x['frame']) for x in pr)
            pdets=detections_from_rows([x for x in pr if int(x['frame'])==pf]); pballs=[x for x in pdets if x.kind=='ball' and x.pitch_xy]
            pball_x=max(pballs,key=lambda x:x.confidence).pitch_xy[0] if pballs else None
            pdec=offside_decision(pdets,prior.get('attacking_team',0),prior.get('direction',1),pball_x,require_halfway=bool(prior.get('matrix')))
            ppitch=draw_pitch(pdets,pdec,prior.get('direction',1),[x for x in pr if int(x['frame'])<=pf])
            st.image(cv2.cvtColor(ppitch,cv2.COLOR_BGR2RGB),caption='2D pitch preview · most recently analyzed frame',use_container_width=True)
        else: st.image(cv2.cvtColor(draw_pitch([],{'status':'insufficient'},1),cv2.COLOR_BGR2RGB),caption='2D pitch preview · players appear after analysis',use_container_width=True)
        if not ready: st.info('Choose a source in the sidebar. For video links, load the link first, then use Analyze video.')
    else:
        st.info('Choose an uploaded clip, supported public video link, or direct RTSP/HLS stream in the sidebar.')
        st.image(cv2.cvtColor(draw_pitch([],{'status':'insufficient'},1),cv2.COLOR_BGR2RGB),caption='2D pitch preview · waiting for a video',use_container_width=True)
    st.markdown('**Project status**')
    st.caption('This app provides estimated object detections, ByteTrack IDs, manual pitch calibration, projected 2D locations, and offside candidate review. Open the module pages to see which outputs are measured, estimated, or unavailable.')

st.markdown('#### 02 / Frame analysis')
if analyze:
    st.session_state.last_result_id=uuid.uuid4().hex
    st.session_state.pop('last_result',None)
    st.session_state.verified_numbers={}; st.session_state.confirmed_passes=[]; st.session_state.evaluation_labels={}
    st.session_state.pop('result_frame_ids',None); st.session_state.pop('review_frame_number',None)
    cap,temp_path=open_source(upload,url,loaded_path)
    if cap is None or not cap.isOpened():
        if mode=='Video link (YouTube / public URL)': st.error('Video link is not loaded. Select Load video from link and wait for it to finish before analysis.')
        elif direct_url: st.error('Could not open this direct video/stream URL. Confirm it is reachable and supported by this computer\'s OpenCV/FFmpeg build; browser pages should use Auto-detect link and load first.')
        elif page_url: st.error('Load the browser video page first using Detect and load video from page.')
        else: st.error('Could not read this uploaded video. Try an MP4 or another supported video format.')
    else:
        try:
            detector=Detector(model_name,conf); fps=float(cap.get(cv2.CAP_PROP_FPS)); count_value=float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not np.isfinite(fps) or fps<=0: fps=25.0
            count=int(count_value) if np.isfinite(count_value) and count_value>0 else 0
            width,height=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width<=0 or height<=0: width,height=1280,720
            output=tempfile.NamedTemporaryFile(delete=False,suffix='.mp4').name
            writer=cv2.VideoWriter(output,cv2.VideoWriter_fourcc(*'avc1'),fps,(width,height)); video_codec='avc1'
            if not writer.isOpened():
                writer.release(); video_codec='mp4v'; writer=cv2.VideoWriter(output,cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
            if not writer.isOpened(): raise RuntimeError('Could not initialize an MP4 encoder. Install an FFmpeg-enabled OpenCV build.')
            status=st.empty(); progress=st.progress(0); frame_col,pitch_col=st.columns([1.55,1]); image_slot=frame_col.empty(); pitch_slot=pitch_col.empty(); latest=None; decision={'status':'insufficient'}; n=0; done=0; started=time.time(); last_detections=[]; records=[]; direction=1 if direction_label=='Left → right' else -1; team=0 if attacking=='Team 1' else 1
            while True:
                if temp_path is None and live_seconds is not None and n/max(fps,.1) >= live_seconds: break
                frame_started=time.perf_counter()
                ok,frame=cap.read()
                if not ok: break
                n+=1
                if (n-1)%stride==0:
                    inference_start=time.perf_counter(); found=detector.detect(frame); inference_ms=(time.perf_counter()-inference_start)*1000
                    found,_=team_colors(frame,found); found=project_players(found,matrix,frame.shape[:2])
                    if jersey_ocr and done % 5 == 0:
                        if tesseract_path:
                            try:
                                import pytesseract
                                pytesseract.pytesseract.tesseract_cmd=tesseract_path
                            except Exception: pass
                        for det in found:
                            if det.kind == 'player': det.jersey_number = read_jersey_number(frame,det.box)
                    balls=[d for d in found if d.kind=='ball' and d.pitch_xy]
                    ball_x=max(balls,key=lambda d:d.confidence).pitch_xy[0] if balls else None
                    decision=offside_decision(found,team,direction,ball_x,require_halfway=matrix is not None); latest=draw_analysis(frame,found,decision,matrix,team); last_detections=found; done+=1
                    for det in found:
                        x1,y1,x2,y2=det.box
                        records.append({'frame':n,'timestamp_seconds':round((n-1)/fps,3),'track_id':det.track_id or '',
                                        'kind':det.kind,'team':det.team if det.team>=0 else '', 'confidence':round(det.confidence,4),
                                        'bbox_x1':x1,'bbox_y1':y1,'bbox_x2':x2,'bbox_y2':y2,
                                        'pitch_x_m':round(det.pitch_xy[0],3) if det.pitch_xy and matrix is not None else '',
                                        'pitch_y_m':round(det.pitch_xy[1],3) if det.pitch_xy and matrix is not None else '',
                                        'map_x':round(det.pitch_xy[0],3) if det.pitch_xy else '',
                                        'map_y':round(det.pitch_xy[1],3) if det.pitch_xy else '',
                                        'jersey_candidate':getattr(det,'jersey_number','') or '',
                                        'inference_ms':round(inference_ms,2)})
                    image_slot.image(cv2.cvtColor(latest,cv2.COLOR_BGR2RGB),caption=f'Live processing · frame {n} · {decision["status"].upper()}',use_container_width=True)
                    map_caption='Homography pitch map · metres' if matrix is not None else 'Approximate image-space pitch map · not metric'
                    pitch_slot.image(cv2.cvtColor(draw_pitch(found,decision,direction),cv2.COLOR_BGR2RGB),caption=map_caption,use_container_width=True)
                writer.write(latest if latest is not None else frame)
                if count and n%5==0: progress.progress(min(n/count,1.0))
                if n%max(1,int(fps*2))==0: status.write(f'Processing frame {n:,}'+(f' / {count:,}' if count else '')+f' · {done} analyzed')
                remaining=(1.0/(max(fps,.1)*playback_speed))-(time.perf_counter()-frame_started)
                if remaining>0: time.sleep(remaining)
            cap.release();writer.release();progress.progress(1.0)
            st.session_state.last_result={'path':output,'source_path':temp_path or loaded_path,'decision':decision,'frames':n,'analyzed':done,'elapsed':time.time()-started,'fps':fps,'video_codec':video_codec,'matrix':matrix is not None,'matrix_data':matrix.tolist() if matrix is not None else None,'records':records,'direction':direction,'attacking_team':team,'run_id':st.session_state.last_result_id,'source_key':source_key}
            status.success(f'Finished · {done:,} analyzed frames in {st.session_state.last_result["elapsed"]:.1f}s.')
        except Exception as e:
            cap.release()
            if temp_path and os.path.exists(temp_path): os.unlink(temp_path)
            st.error(f'Analysis could not start or finish: {e}')

if 'last_result' in st.session_state:
    r=st.session_state.last_result; rows=r.get('records',[]); frame_ids=sorted({int(x['frame']) for x in rows})
    if frame_ids:
        if st.session_state.get('result_frame_ids') != frame_ids:
            st.session_state.result_frame_ids=frame_ids; st.session_state.review_frame_idx=len(frame_ids)-1
        st.markdown('#### 03 / Match analysis dashboards')
        if len(frame_ids)>1:
            requested_frame=st.slider('Choose an analyzed frame (select the pass frame for offside review)',min_value=frame_ids[0],max_value=frame_ids[-1],value=frame_ids[-1],step=max(1,stride),key='review_frame_number')
        else:
            requested_frame=frame_ids[0]; st.caption(f'Only one analyzed frame is available: {requested_frame}.')
        selected_index=min(range(len(frame_ids)),key=lambda i:abs(frame_ids[i]-requested_frame))
        selected_frame=frame_ids[selected_index]
        st.caption(f'Nearest analyzed frame: {selected_frame} · {selected_frame/max(r.get("fps",25),.1):.2f} seconds')
        selected_rows=[x for x in rows if int(x['frame'])==selected_frame]
        selected_detections=detections_from_rows(selected_rows)
        matrix=np.asarray(r['matrix_data'],dtype=np.float64) if r.get('matrix_data') else None
        direction=r.get('direction',1); team=r.get('attacking_team',0)
        ball_dets=[d for d in selected_detections if d.kind=='ball' and d.pitch_xy]
        ball_x=max(ball_dets,key=lambda d:d.confidence).pitch_xy[0] if ball_dets else None
        selected_decision=offside_decision(selected_detections,team,direction,ball_x,require_halfway=matrix is not None)
        source_frame=load_frame(r.get('source_path'),selected_frame,r['path'])
        selected_image=draw_analysis(source_frame,selected_detections,selected_decision,matrix,team) if source_frame is not None else None
        pitch_image=draw_pitch(selected_detections,selected_decision,direction,[x for x in rows if int(x['frame'])<=selected_frame])

        by_player=defaultdict(list)
        for row in rows:
            if row.get('track_id') not in ('',None): by_player[int(row['track_id'])].append(row)
        player_stats=[]
        for pid, obs in by_player.items():
            obs.sort(key=lambda x:int(x['frame'])); teams=[int(x['team']) for x in obs if x.get('team') not in ('',None)]
            jerseys=[str(x['jersey_candidate']) for x in obs if x.get('jersey_candidate')]
            votes=Counter(jerseys); jersey=votes.most_common(1)[0][0] if votes else ''
            positions=[(float(x['pitch_x_m']),float(x['pitch_y_m']),int(x['frame'])) for x in obs if x.get('pitch_x_m') not in ('',None) and x.get('pitch_y_m') not in ('',None)]
            distance=0.0
            for p0,p1 in zip(positions,positions[1:]):
                if p1[2]-p0[2] <= 25: distance+=float(np.hypot(p1[0]-p0[0],p1[1]-p0[1]))
            elapsed_player=max(0,(int(obs[-1]['frame'])-int(obs[0]['frame']))/max(r.get('fps',25),.1))
            speed=distance/elapsed_player*3.6 if elapsed_player>0 and positions else 0
            identity='No OCR read'
            if len(votes)==1 and votes[jersey]>=2: identity='Consistent OCR candidate · review'
            elif len(votes)>1: identity='Conflicting shirt reads · verify'
            verified=st.session_state.get('verified_numbers',{}).get(str(pid),'')
            if verified: identity='Verified by reviewer'
            player_stats.append({'Track ID':pid,'Team':f'Team {Counter(teams).most_common(1)[0][0]+1}' if teams else 'Unclassified',
                                 'Shirt # candidate':jersey or '—','Verified shirt #':verified or '—','Identity check':identity,'Frames seen':len(obs),
                                 'Mean confidence':round(float(np.mean([float(x['confidence']) for x in obs])),3),
                                 'First frame':int(obs[0]['frame']),'Last frame':int(obs[-1]['frame']),
                                 'Estimated distance (m)':round(distance,1) if positions else 'Needs pitch calibration',
                                 'Approx avg speed (km/h)':round(speed,1) if positions else 'Needs pitch calibration'})
        shirt_index=defaultdict(list)
        for p in player_stats:
            if p['Shirt # candidate']!='—': shirt_index[(p['Team'],p['Shirt # candidate'])].append(p['Track ID'])
        shirt_conflicts={str(k):v for k,v in shirt_index.items() if len(v)>1}

        dashboard_history=[x for x in rows if int(x['frame'])<=selected_frame]
        pitch_history=draw_pitch(selected_detections,selected_decision,direction,dashboard_history)
        if 'confirmed_passes' not in st.session_state: st.session_state.confirmed_passes=[]
        if 'evaluation_labels' not in st.session_state: st.session_state.evaluation_labels={}
        run_id=r.get('run_id','analysis')
        involvement=st.session_state.get(f'involvement_{run_id}_{selected_frame}','Not reviewed')
        possession_labels,possession_counts,possession_share=possession_by_frame(rows)
        latency_mean,latency_p95=mean_latency(rows)

        if dashboard=='Home':
            st.markdown('#### Current analysis at a glance')
            a,b,c,d=st.columns(4); a.metric('Analyzed frames',r['analyzed']); b.metric('Tracked players',len(player_stats)); c.metric('Selected frame',selected_frame); d.metric('Offside status',selected_decision['status'].replace('_',' ').title())
            st.image(cv2.cvtColor(pitch_history,cv2.COLOR_BGR2RGB),caption='2D pitch preview · IDs, team clusters, trails and offside candidates',use_container_width=True)
        elif dashboard=='Video analysis':
            st.markdown('#### Video analysis / Playback and frame review')
            st.caption('Use the video controls to play, pause, change speed, and step one source frame. The analyzed-frame slider above moves to frames with saved detections.')
            video_player(r.get('source_path') or r['path'],r.get('fps',25))
            a,b=st.columns([1.4,1])
            with a:
                if selected_image is not None: st.image(cv2.cvtColor(selected_image,cv2.COLOR_BGR2RGB),caption=f'Analyzed frame {selected_frame} · detections and estimated offside line',use_container_width=True)
            with b: st.image(cv2.cvtColor(pitch_history,cv2.COLOR_BGR2RGB),caption='Tactical pitch preview with player trails',use_container_width=True)
            frame_counts=Counter(int(x['frame']) for x in rows)
            st.line_chart([{'Frame':k,'Detections':v} for k,v in sorted(frame_counts.items())],x='Frame',y='Detections')
        elif dashboard=='Tactical pitch':
            st.markdown('#### Tactical pitch / Homography reconstruction')
            st.image(cv2.cvtColor(pitch_history,cv2.COLOR_BGR2RGB),caption='105 × 68 m pitch · dots are projected player feet, yellow path is ball trail, line is offside estimate',use_container_width=True)
            x_label='Pitch X (m)' if matrix is not None else 'Image-map X (not metres)'
            y_label='Pitch Y (m)' if matrix is not None else 'Image-map Y (not metres)'
            st.dataframe([{'Track ID':d.track_id,'Team':f'Team {d.team+1}' if d.team>=0 else 'Unknown',x_label:round(d.pitch_xy[0],2) if d.pitch_xy else None,y_label:round(d.pitch_xy[1],2) if d.pitch_xy else None} for d in selected_detections if d.kind=='player'],use_container_width=True,hide_index=True)
        elif dashboard=='Offside analysis':
            st.markdown('#### Offside analysis / Review the pass frame')
            st.markdown('**Optional manual correction for this pass frame**')
            use_defender_override=st.checkbox('Set the second-last defender x-coordinate manually',key=f'defender_override_{run_id}_{selected_frame}')
            defender_default=selected_decision.get('defender_x')
            coord_unit='metres' if matrix is not None else 'normalized image x (0-105)'
            defender_override=st.number_input(f'Second-last defender x ({coord_unit})',min_value=0.0,max_value=105.0,value=float(defender_default if defender_default is not None else 52.5),step=.25,key=f'defender_x_{run_id}_{selected_frame}') if use_defender_override else None
            use_ball_override=st.checkbox('Set ball x-coordinate manually (if ball detection is missing)',key=f'ball_override_{run_id}_{selected_frame}')
            if use_ball_override and source_frame is not None:
                st.caption('Optional: click the ball in the source frame to set its pitch x-coordinate.')
                source_rgb=cv2.cvtColor(source_frame,cv2.COLOR_BGR2RGB); original_h,original_w=source_rgb.shape[:2]; shown_w=min(original_w,900); shown_h=int(original_h*shown_w/original_w)
                clicked_ball=streamlit_image_coordinates(Image.fromarray(cv2.resize(source_rgb,(shown_w,shown_h))),key=f'ball_pick_{run_id}_{selected_frame}',width=shown_w)
                if clicked_ball:
                    image_point=np.float32([[[clicked_ball['x']*original_w/shown_w,clicked_ball['y']*original_h/shown_h]]])
                    if matrix is not None: pitch_click=cv2.perspectiveTransform(image_point,matrix)[0,0]
                    else: pitch_click=np.asarray([image_point[0,0,0]/original_w*105.0,image_point[0,0,1]/original_h*68.0])
                    st.session_state[f'manual_ball_value_{run_id}_{selected_frame}']=float(np.clip(pitch_click[0],0,105))
                    st.session_state[f'ball_x_{run_id}_{selected_frame}']=st.session_state[f'manual_ball_value_{run_id}_{selected_frame}']
            ball_default=float(st.session_state.get(f'manual_ball_value_{run_id}_{selected_frame}',ball_x if ball_x is not None else 52.5))
            ball_override=st.number_input(f'Ball x ({coord_unit})',min_value=0.0,max_value=105.0,value=ball_default,step=.25,key=f'ball_x_{run_id}_{selected_frame}') if use_ball_override else ball_x
            if use_defender_override or use_ball_override:
                selected_decision=offside_decision(selected_detections,team,direction,ball_override,defender_override,require_halfway=matrix is not None)
                selected_image=draw_analysis(source_frame,selected_detections,selected_decision,matrix,team) if source_frame is not None else None
                pitch_history=draw_pitch(selected_detections,selected_decision,direction,dashboard_history)
            a,b,c=st.columns(3); a.metric('Frame verdict',{'candidate':'POSSIBLE OFFSIDE POSITION','close':'TOO CLOSE TO CALL','onside':'NO CANDIDATE','insufficient':'INSUFFICIENT DATA'}.get(selected_decision['status'],'Unknown'))
            unit='m' if matrix is not None else 'normalized x'
            b.metric('Estimated line x',f"{selected_decision['line_x']:.2f} {unit}" if selected_decision.get('line_x') is not None else 'Unavailable')
            c.metric('Second-last opponent x',f"{selected_decision['defender_x']:.2f} {unit}" if selected_decision.get('defender_x') is not None else 'Unavailable')
            a,b=st.columns([1.55,1])
            with a:
                if selected_image is not None: st.image(cv2.cvtColor(selected_image,cv2.COLOR_BGR2RGB),caption='Cyan = estimated line · red box = potential offside-position candidate',use_container_width=True)
            with b: st.image(cv2.cvtColor(pitch_history,cv2.COLOR_BGR2RGB),caption='2D pitch view · red player markers are candidates',use_container_width=True)
            candidate_ids=[x.get('track_id') for x in selected_decision.get('candidates',[]) if x.get('ahead')]
            if candidate_ids: st.error('Potential candidate track ID(s): '+', '.join(f'#{x}' for x in candidate_ids if x is not None))
            elif selected_decision['status']=='close': st.warning('One or more attackers are inside the ±0.75 m uncertainty band. Review the frame and line manually; no forced verdict.')
            else: st.success('No detected attacker is beyond the estimated line in this frame.')
            st.markdown('**Why this result?**')
            if selected_decision.get('line_x') is None: st.write(selected_decision.get('reason','The line needs an attacker and two opponents in the selected frame.'))
            else:
                basis=('the second-last opponent, ball, and halfway line in calibrated pitch coordinates.' if matrix is not None else 'the second-last opponent and ball in normalized image coordinates; the halfway line cannot be assessed without calibration.')
                st.write(f"Attack is toward {'increasing' if direction==1 else 'decreasing'} x. The estimated line uses {basis}"
                         +(' A ball detection was used.' if ball_x is not None else ' No ball coordinate was available, so the defender line sets the threshold.'))
            if matrix is None: st.warning('No four-corner homography is set. This line and 2D layout use normalized image positions, not real metres; the halfway-line rule is not assessed.')
            st.caption('This estimates offside position, not an offence. Confirm exact pass instant and active involvement; keeper identity is not automatically classified.')
            involvement=st.selectbox('Manual active-involvement review',['Not reviewed','Yes — involved in active play','No — no active involvement'],key=f'involvement_{run_id}_{selected_frame}')
            st.write('Attacking team cluster:',f'Team {team+1}','· Attack direction:', 'Left to right' if direction==1 else 'Right to left')
        elif dashboard=='Player analytics':
            st.markdown('#### Player analytics / Individual routes and identity review')
            ids=[x['Track ID'] for x in player_stats]
            if ids:
                player_id=st.selectbox('Select tracked player',ids,key=f'analytics_player_id_{run_id}')
                chosen=next(x for x in player_stats if x['Track ID']==player_id)
                player_rows=[x for x in rows if str(x.get('track_id'))==str(player_id)]
                a,b=st.columns([1,1.2])
                with a:
                    ph=draw_position_heatmap(rows,player_id=player_id)
                    if ph is not None: st.image(cv2.cvtColor(ph,cv2.COLOR_BGR2RGB),caption=f'Heatmap for track #{player_id}',use_container_width=True)
                    else: st.image(cv2.cvtColor(pitch_history,cv2.COLOR_BGR2RGB),caption='2D pitch · no calibrated track heatmap yet',use_container_width=True)
                with b:
                    st.metric('Estimated distance',f"{chosen['Estimated distance (m)']} m" if isinstance(chosen['Estimated distance (m)'],(int,float)) else chosen['Estimated distance (m)'])
                    st.metric('Approx average speed',f"{chosen['Approx avg speed (km/h)']} km/h" if isinstance(chosen['Approx avg speed (km/h)'],(int,float)) else chosen['Approx avg speed (km/h)'])
                    st.write('Shirt number:',chosen['Verified shirt #'],'· OCR candidate:',chosen['Shirt # candidate'],'·',chosen['Identity check'])
                    if player_rows and matrix is not None: st.line_chart([{'Seconds':x['timestamp_seconds'],'Pitch x (m)':x['pitch_x_m'] if x['pitch_x_m']!='' else None,'Pitch y (m)':x['pitch_y_m'] if x['pitch_y_m']!='' else None} for x in player_rows],x='Seconds')
                    elif matrix is None: st.caption('Calibrate the pitch to show routes in metres; the normalized pitch map remains available above.')
                st.caption('Speed and distance are rough ground-plane estimates from sampled detections; sprints and fatigue are not yet measured.')
                with st.expander('Verify shirt number / player identity'):
                    chosen_id=str(player_id); shirt=st.text_input('Confirmed shirt number',value=st.session_state.get('verified_numbers',{}).get(chosen_id,''),key=f'verify_shirt_{run_id}_{chosen_id}')
                    if st.button('Save verified number'):
                        st.session_state.setdefault('verified_numbers',{})[chosen_id]=shirt.strip(); st.rerun()
                st.dataframe(player_stats,use_container_width=True,hide_index=True)
            else: st.info('No persistent player IDs were returned. Try clearer footage or lower the detection threshold.')
            st.image(cv2.cvtColor(pitch_history,cv2.COLOR_BGR2RGB),caption='2D pitch reconstruction · current selected frame',use_container_width=True)
        elif dashboard=='Team analytics':
            st.markdown('#### Team analytics / Possession and reviewed passes')
            a,b,c=st.columns(3)
            for col,label in zip((a,b,c),('Team 1','Team 2','Contested')): col.metric(f'{label} possession estimate',f"{possession_share.get(label,0):.1f}%")
            st.caption(f"Ball-to-nearest-player heuristic · Unknown frames: {possession_counts.get('Unknown',0)}. Proximity is not confirmed possession.")
            player_ids=[x['Track ID'] for x in player_stats]
            if len(player_ids)>=2:
                with st.form('confirm_pass_form'):
                    from_id=st.selectbox('Passer track ID',player_ids); to_id=st.selectbox('Receiver track ID',player_ids,index=1); confirm=st.form_submit_button('Add manually confirmed pass')
                    if confirm and from_id!=to_id:
                        st.session_state.confirmed_passes.append({'from':from_id,'to':to_id,'frame':selected_frame,'timestamp_seconds':round(selected_frame/max(r.get('fps',25),.1),2)})
            st.image(cv2.cvtColor(team_network_pitch(selected_detections,selected_decision,direction,player_stats,st.session_state.confirmed_passes,dashboard_history),cv2.COLOR_BGR2RGB),caption='2D team pitch · arrows show manually confirmed track-to-track passes',use_container_width=True)
            if st.session_state.confirmed_passes: st.dataframe(st.session_state.confirmed_passes,use_container_width=True,hide_index=True)
            h1,h2=st.columns(2)
            for idx,col in enumerate((h1,h2)):
                with col:
                    heat=draw_position_heatmap(rows,team=idx)
                    if heat is not None: st.image(cv2.cvtColor(heat,cv2.COLOR_BGR2RGB),caption=f'Team {idx+1} position density',use_container_width=True)
            st.info('Formation is not assigned: this prototype does not yet identify goalkeepers or verify that all ten outfield players are visible.')
        elif dashboard=='Ball analytics':
            st.markdown('#### Ball analytics / Trail and movement')
            ball_rows=[x for x in rows if x['kind']=='ball' and x.get('map_x') not in ('',None)]
            ball_speeds=[]
            if matrix is not None:
                for p0,p1 in zip(ball_rows,ball_rows[1:]):
                    dt=float(p1['timestamp_seconds'])-float(p0['timestamp_seconds'])
                    if 0<dt<=2:
                        dist=float(np.hypot(float(p1['pitch_x_m'])-float(p0['pitch_x_m']),float(p1['pitch_y_m'])-float(p0['pitch_y_m'])))
                        ball_speeds.append({'Seconds':float(p1['timestamp_seconds']),'Estimated speed (m/s)':dist/dt})
            a,b=st.columns([1.2,1])
            with a: st.image(cv2.cvtColor(pitch_history,cv2.COLOR_BGR2RGB),caption='Yellow = detected ball trail on the 2D pitch',use_container_width=True)
            with b:
                st.metric('Ball observations',len(ball_rows)); st.metric('Possession samples',len(possession_labels))
                st.caption('Ball position and speed are approximate; center projection can be wrong for airborne balls.' if matrix is not None else 'Image-space ball trail is shown; speed in m/s requires a calibrated pitch.')
            if ball_speeds: st.line_chart(ball_speeds,x='Seconds',y='Estimated speed (m/s)')
            elif ball_rows and matrix is None: st.line_chart([{'Seconds':float(x['timestamp_seconds']),'Normalized x':float(x['map_x'])} for x in ball_rows],x='Seconds',y='Normalized x')
            possession_codes={'Unknown':0,'Contested':1,'Team 1':2,'Team 2':3}
            st.line_chart([{'Frame':k,'Possession code':possession_codes[v]} for k,v in sorted(possession_labels.items())],x='Frame',y='Possession code')
            st.caption('Possession chart codes: 0 unknown, 1 contested, 2 Team 1 estimate, 3 Team 2 estimate.')
            st.info('Automatic pass and shot recognition is not enabled. Confirmed passes are entered in Team analytics.')
        elif dashboard=='Camera & performance':
            st.markdown('#### Camera and performance / Measured versus unknown')
            a,b,c,d=st.columns(4); a.metric('Processing FPS',f"{r['frames']/max(r['elapsed'],.001):.1f}"); b.metric('Mean YOLO latency',f'{latency_mean:.1f} ms' if latency_mean is not None else 'Unknown')
            c.metric('95th percentile latency',f'{latency_p95:.1f} ms' if latency_p95 is not None else 'Unknown'); d.metric('Calibration inputs',f"{len(st.session_state.get('calibration',[]))}/4")
            st.image(cv2.cvtColor(pitch_history,cv2.COLOR_BGR2RGB),caption='2D pitch preview · calibration geometry status',use_container_width=True)
            st.write('Calibration quality:','4-point homography available' if r['matrix'] else 'Not calibrated')
            st.caption('Calibration reprojection error is not reported because four-point fitting alone is not an independent accuracy check. Camera pan/zoom compensation is not implemented.')
            try:
                import psutil
                st.metric('Current CPU use snapshot',f'{psutil.cpu_percent(interval=.1):.0f}%')
            except Exception: st.caption('CPU utilization is not sampled (optional psutil package unavailable).')
            try:
                import torch
                st.metric('CUDA available', 'Yes' if torch.cuda.is_available() else 'No')
                if torch.cuda.is_available(): st.metric('GPU memory allocated',f'{torch.cuda.memory_allocated()/1024**2:.0f} MiB')
            except Exception: st.caption('GPU utilization telemetry is unavailable.')
            st.line_chart([{'Frame':int(x['frame']),'Inference latency (ms)':float(x['inference_ms'])} for x in rows if x.get('inference_ms')],x='Frame',y='Inference latency (ms)')
        elif dashboard=='Classical view':
            st.markdown('#### Classical CV / Grass mask, edges and Hough lines')
            if source_frame is not None:
                grass,edges,overlay,line_count=draw_classical_views(source_frame)
                a,b=st.columns(2)
                with a: st.image(cv2.cvtColor(source_frame,cv2.COLOR_BGR2RGB),caption='Paused source frame',use_container_width=True); st.image(grass,caption='HSV grass mask',use_container_width=True)
                with b: st.image(edges,caption='Canny edges',use_container_width=True); st.image(cv2.cvtColor(overlay,cv2.COLOR_BGR2RGB),caption=f'Hough line segments (view only): {line_count}',use_container_width=True)
                st.image(cv2.cvtColor(pitch_history,cv2.COLOR_BGR2RGB),caption='2D pitch reconstruction for this frame',use_container_width=True)
            else: st.warning('Source frame not available for classical CV views.')
            st.caption('Grass color thresholds and Hough segments are exploratory visualizations; they are not automatically matched to the pitch template.')
        elif dashboard=='Evaluation':
            st.markdown('#### Evaluation / Compare reviewed frames with references')
            a,b=st.columns([1.4,1])
            with a:
                if selected_image is not None:
                    st.image(cv2.cvtColor(selected_image,cv2.COLOR_BGR2RGB),caption='Selected frame to label',use_container_width=True)
                else:
                    st.info('No frame available')
            with b: st.image(cv2.cvtColor(pitch_history,cv2.COLOR_BGR2RGB),caption='2D pitch and estimated line',use_container_width=True)
            label=st.selectbox('Reference label for selected frame',['Unlabeled','No offside position','Potential offside position'],key=f'eval_label_{run_id}_{selected_frame}')
            if st.button('Save reference label for this frame') and label!='Unlabeled':
                st.session_state.evaluation_labels[str(selected_frame)]={'reference':label,'prediction':selected_decision['status'],'frame':selected_frame}; st.rerun()
            eval_rows=list(st.session_state.evaluation_labels.values())
            scored=[x for x in eval_rows if x['prediction'] in ('candidate','onside')]
            tp=sum(x['reference']=='Potential offside position' and x['prediction']=='candidate' for x in scored)
            tn=sum(x['reference']=='No offside position' and x['prediction']=='onside' for x in scored)
            fp=sum(x['reference']=='No offside position' and x['prediction']=='candidate' for x in scored)
            fn=sum(x['reference']=='Potential offside position' and x['prediction']=='onside' for x in scored)
            st.metric('Manually labeled frames scored',len(scored))
            if scored: st.write({'accuracy':round((tp+tn)/len(scored),3),'precision':round(tp/max(1,tp+fp),3),'recall':round(tp/max(1,tp+fn),3),'TP':tp,'TN':tn,'FP':fp,'FN':fn})
            st.dataframe([{'Metric':'Offside candidate accuracy','Status':'Measured against manually entered frame labels' if scored else 'Not measured · add reference labels','Sample size':len(scored)},
                          {'Metric':'Detection precision / recall','Status':'Not measured · ground-truth boxes required','Sample size':0},
                          {'Metric':'Tracking IDF1 / HOTA','Status':'Not measured · annotated trajectories required','Sample size':0},
                          {'Metric':'Homography position RMSE','Status':'Not measured · surveyed pitch points required','Sample size':0}],use_container_width=True,hide_index=True)
        elif dashboard=='Export':
            st.markdown('#### Export / Recorded data and report files')
            video=b''
            if os.path.exists(r['path']):
                with open(r['path'],'rb') as f: video=f.read()
                st.download_button('Annotated video (MP4)',video,'pitchvision-annotated.mp4','video/mp4',use_container_width=True)
            detections_csv=csv_text(rows); player_csv=csv_text(player_stats)
            st.download_button('Tracking and detection records (CSV)',detections_csv,'pitchvision-tracks.csv','text/csv',use_container_width=True)
            st.download_button('Player statistics (CSV)',player_csv,'pitchvision-player-stats.csv','text/csv',use_container_width=True)
            st.download_button('Manually confirmed passes (CSV)',csv_text(st.session_state.confirmed_passes),'pitchvision-passes.csv','text/csv',use_container_width=True)
            export_json={'summary':{'source_frames':r['frames'],'analyzed_frames':r['analyzed'],'elapsed_seconds':r['elapsed'],'calibrated':r['matrix']},'selected_frame':selected_frame,'selected_offside_analysis':selected_decision,'active_involvement_review':involvement,'detections':rows,'player_stats':player_stats,'confirmed_passes':st.session_state.confirmed_passes,'manual_evaluation_labels':list(st.session_state.evaluation_labels.values())}
            json_bytes=json.dumps(export_json,indent=2).encode('utf-8')
            st.download_button('Full analysis data (JSON)',json_bytes,'pitchvision-analysis.json','application/json',use_container_width=True)
            snapshot=b''
            if selected_image is not None: _,encoded=cv2.imencode('.png',selected_image); snapshot=encoded.tobytes()
            st.download_button('Selected annotated frame (PNG)',snapshot,'pitchvision-selected-frame.png','image/png',disabled=not snapshot,use_container_width=True)
            report=f"PitchVision match report\nFrames analyzed: {r['analyzed']} / {r['frames']}\nProcessing throughput: {r['frames']/max(r['elapsed'],.001):.2f} FPS\nSelected frame: {selected_frame}\nOffside candidate status: {selected_decision['status']}\nPlayer tracks: {len(player_stats)}\nCalibration: {'four-point homography set' if r['matrix'] else 'not calibrated'}\nConfirmed passes: {len(st.session_state.confirmed_passes)}\nMetrics are estimated unless backed by a manually labeled evaluation set.\n"
            st.download_button('One-page text match report',report,'pitchvision-match-report.txt','text/plain',use_container_width=True)
            bundle=io.BytesIO()
            with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as zf:
                zf.writestr('pitchvision-analysis.json',json_bytes); zf.writestr('pitchvision-tracks.csv',detections_csv); zf.writestr('pitchvision-player-stats.csv',player_csv); zf.writestr('pitchvision-passes.csv',csv_text(st.session_state.confirmed_passes)); zf.writestr('pitchvision-match-report.txt',report)
                if video: zf.writestr('pitchvision-annotated.mp4',video)
                if snapshot: zf.writestr('pitchvision-selected-frame.png',snapshot)
            st.download_button('Complete analysis bundle (ZIP)',bundle.getvalue(),'pitchvision-results.zip','application/zip',type='primary',use_container_width=True)
    else:
        st.warning('The video opened but no detectable objects were recorded. Try a different clip, reduce detection confidence, or confirm YOLO model weights are available.')
elif dashboard!='Home':
    st.info(f'The {dashboard} dashboard will populate after you load a source and analyze a clip. The small pitch view will show player positions once detections are available.')
    st.image(cv2.cvtColor(draw_pitch([],{'status':'insufficient'},1),cv2.COLOR_BGR2RGB),caption='2D pitch preview · waiting for analysis',use_container_width=True)

with st.expander('How the computer vision works'):
    st.markdown('''
**1. Object detection.** Ultralytics YOLO predicts person and sports-ball boxes (COCO classes 0 and 32).

**2. Team color clustering.** Median upper-torso HSV samples are grouped with two-cluster k-means. Team IDs are frame-level estimates and may switch when kits or lighting are similar.

**3. Homography and pitch reconstruction.** Four clicked image points map to a canonical 105 × 68 m pitch using a planar projective transform. Player foot points (bottom-center of each box) project into pitch coordinates; the tactical map is rendered in metres.

**4. Offside line.** The app estimates the second-last opponent's x-coordinate and compares attacking player foot positions against the ball and halfway line. The line is projected into the camera frame. Select an analyzed frame near the pass moment for review. The prototype does not reliably identify the exact pass instant, goalkeeper, or active involvement; it flags candidates rather than making a referee decision.

**5. Player identity.** ByteTrack IDs persist across neighboring frames. Optional Tesseract OCR samples shirt digits; the player dashboard groups observations by track ID and flags inconsistent or duplicate number candidates for manual review.

**Good footage:** elevated wide-angle camera, visible pitch corners, separated players and contrasting kits. Live URLs must be direct HLS/RTSP/video streams reachable by OpenCV/FFmpeg.
''')
st.markdown('<hr><span class="eyebrow">PITCH VISION · OFFSIDE CANDIDATE DETECTION · HOMOGRAPHY RECONSTRUCTION</span>',unsafe_allow_html=True)

