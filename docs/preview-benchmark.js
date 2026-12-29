"use strict";

(() => {
  const nextFrame=()=>new Promise(resolve=>requestAnimationFrame(resolve));
  const usedHeap=()=>performance.memory?.usedJSHeapSize??null;
  const sample=()=>({
    pending:pendingFrames.size,
    queued:queuedScrubFrame===null?0:1
  });
  const waitForDrain=async(maxMs)=>{
    const start=performance.now();
    while(drainingScrub||pendingFrames.size){
      if(performance.now()-start>maxMs)throw Error("scrub drain timed out");
      await nextFrame();
    }
    return performance.now()-start;
  };
  const targetFor=(pattern,t,last)=>{
    if(pattern==="forward")return Math.round(t*last);
    if(pattern==="reverse")return Math.round((1-t)*last);
    if(pattern==="pingpong"){
      const phase=(t*2)%2;
      return Math.round((phase<=1?phase:2-phase)*last);
    }
    throw Error(`unknown scrub pattern: ${pattern}`);
  };
  const endpointFor=(pattern,last)=>pattern==="forward"?last:0;

  window.runPreviewBenchmark=async(options={})=>{
    const cycles=options.cycles??3;
    const durationMs=options.durationMs??1000;
    const patterns=options.patterns??["reverse","forward","pingpong"];
    const workerDelayMs=options.workerDelayMs??0;
    if(!Number.isInteger(cycles)||cycles<1||cycles>100)
      throw RangeError("cycles must be an integer from 1 to 100");
    if(!Number.isFinite(durationMs)||durationMs<100||durationMs>60000)
      throw RangeError("durationMs must be from 100 to 60000");
    if(!Array.isArray(patterns)||patterns.length===0||
       patterns.some(pattern=>!["forward","reverse","pingpong"].includes(pattern)))
      throw Error("patterns must contain forward, reverse, and/or pingpong");
    if(!Number.isFinite(workerDelayMs)||workerDelayMs<0||workerDelayMs>60000)
      throw RangeError("workerDelayMs must be from 0 to 60000");
    if(!frameIndex||!parseWorker)
      throw Error("load a valid CSV before running the benchmark");
    if(running||drainingScrub||scrubDrainPromise)
      throw Error("preview must be idle before running the benchmark");
    await waitForDrain(30000);
    if(running||drainingScrub||queuedScrubFrame!==null)
      throw Error("preview became active while preparing the benchmark");

    const worker=parseWorker;
    const nativePost=worker.postMessage.bind(worker);
    const last=frameIndex.length/3-1;
    const results=[];
    let maxPending=0,maxQueued=0,cycleMaxPending=0,cycleMaxQueued=0;
    const recordQueue=()=>{
      const state=sample();
      maxPending=Math.max(maxPending,state.pending);
      maxQueued=Math.max(maxQueued,state.queued);
      cycleMaxPending=Math.max(cycleMaxPending,state.pending);
      cycleMaxQueued=Math.max(cycleMaxQueued,state.queued);
    };
    if(workerDelayMs){
      worker.postMessage=(message,...rest)=>{
        if(message?.type==="frame")
          return setTimeout(()=>nativePost(message,...rest),workerDelayMs);
        return nativePost(message,...rest);
      };
    }
    const clipDurationMs=frameIndex[last*3]*1000;
    const worstPlaybackMs=Math.min(120000,Math.max(
      clipDurationMs,workerDelayMs*(last+1)
    ));
    if(cycles*(durationMs+worstPlaybackMs+5000)>300000){
      if(parseWorker===worker)worker.postMessage=nativePost;
      throw RangeError("estimated benchmark time exceeds five minutes");
    }
    try{
      for(let cycle=0;cycle<cycles;cycle++){
        const pattern=patterns[cycle%patterns.length];
        cycleMaxPending=0;cycleMaxQueued=0;
        const scrubStart=performance.now();
        let inputs=0;
        while(true){
          const now=await nextFrame();
          const t=Math.min(1,(now-scrubStart)/durationMs);
          const target=targetFor(pattern,t,last);
          slider.value=target;
          slider.dispatchEvent(new Event("input",{bubbles:true}));
          inputs++;
          recordQueue();
          if(t>=1)break;
        }
        const expected=endpointFor(pattern,last);
        slider.value=expected;
        slider.dispatchEvent(new Event("input",{bubbles:true}));
        recordQueue();
        const inputMs=performance.now()-scrubStart;
        const drainMs=await waitForDrain(Math.max(30000,workerDelayMs*5+5000));
        recordQueue();
        const scrubFrame=currentIndex;
        if(scrubFrame!==expected)
          throw Error(`scrub target ${expected} ended on frame ${scrubFrame}`);
        const heapAfterScrub=usedHeap();

        let playbackMaxPending=0,maxRafMs=0,previous=performance.now();
        const playStartRequest=performance.now();
        play.click();
        while(!running){
          if(performance.now()-playStartRequest>30000)
            throw Error("playback did not start");
          await nextFrame();
        }
        const playbackStart=performance.now();
        while(running){
          const now=await nextFrame();
          playbackMaxPending=Math.max(playbackMaxPending,pendingFrames.size);
          maxRafMs=Math.max(maxRafMs,now-previous);
          previous=now;
          if(now-playbackStart>120000){
            stop();
            throw Error("playback exceeded 120 seconds");
          }
        }
        if(parseWorker!==worker)throw Error("Worker changed during the benchmark");
        if(currentIndex!==last)
          throw Error(`playback ended on frame ${currentIndex}, expected ${last}`);
        results.push({
          cycle:cycle+1,pattern,inputs,inputMs,drainMs,expected,scrubFrame,
          playbackMs:performance.now()-playbackStart,playbackFrame:currentIndex,
          pendingPeak:cycleMaxPending,queuedPeak:cycleMaxQueued,
          playbackMaxPending,maxRafMs,
          heapAfterScrub,heapAfterPlayback:usedHeap(),
          pending:pendingFrames.size,queued:queuedScrubFrame,
          draining:drainingScrub
        });
      }
    }finally{
      if(parseWorker===worker)worker.postMessage=nativePost;
    }
    return {
      startedAt:new Date().toISOString(),
      config:{cycles,durationMs,patterns,workerDelayMs},
      csvBytes:file.files[0]?.size??null,
      frameCount:frameIndex.length/3,
      agentCount:agents,
      scrubPeaks:{pending:maxPending,queued:maxQueued},
      results,
      final:{
        currentIndex,pending:pendingFrames.size,requestCount:requestByFrame.size,
        queued:queuedScrubFrame,draining:drainingScrub,
        cacheFrames:frameCache.size,
        cacheBytes:[...frameCache.values()].reduce((bytes,frame)=>bytes+frame.points.byteLength,0),
        heapUsed:usedHeap()
      }
    };
  };
})();
