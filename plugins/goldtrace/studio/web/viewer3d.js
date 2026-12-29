// Offline viewer. Pass a dedicated, CSS-sized canvas. Texture coordinates use
// image rows (v=0 at the top), including for ImageBitmaps, without unpack flips.
(() => {
  'use strict';

  const RAD = Math.PI / 180;
  const HOME_DISTANCE = 3.15;
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const shortest = degrees => ((degrees % 360 + 540) % 360) - 180;
  const FINISH = { enig: [1, .8, .34], hasl: [.88, .90, .94], osp: [.95, .64, .50] };
  const MASK = {
    black: '#191b20', blue: '#215f98', green: '#28694f', red: '#9d3a38',
    white: '#dedbd1', purple: '#75518a', yellow: '#c39936'
  };
  const SLOTS = ['topAlbedoImg', 'topMetalImg', 'bottomAlbedoImg', 'bottomMetalImg'];

  const vertex = `#version 300 es
    layout(location=0) in vec3 aPosition;
    layout(location=1) in vec3 aNormal;
    layout(location=2) in vec2 aUV;
    uniform mat3 uRotation;
    uniform vec2 uProjection;
    uniform float uDistance;
    out vec3 vLocal, vWorld, vNormal;
    out vec2 vUV;
    void main() {
      vLocal = aPosition;
      vWorld = uRotation * aPosition;
      vNormal = uRotation * aNormal;
      vUV = aUV;
      float w = uDistance - vWorld.z;
      // Perspective depth, near = 0.025, far = 12.
      gl_Position = vec4(vWorld.xy * uProjection, 1.0041754*w - 0.0501044, w);
    }`;

  const fragment = `#version 300 es
    precision highp float;
    uniform sampler2D uAlbedo, uMetal, uOpposite;
    uniform mat3 uRotation;
    uniform vec3 uF0, uMaskColor;
    uniform vec2 uSizeMm;
    uniform float uDistance, uThicknessMm, uLight, uSide;
    uniform bool uHasAlbedo;
    in vec3 vLocal, vWorld, vNormal;
    in vec2 vUV;
    out vec4 color;

    // Rectangular area emitters projected onto the direction sphere. Broader
    // lobes integrate a larger solid angle as the finish gets rougher.
    float panel(vec3 r, vec3 axis, vec2 extent, float blur, float roll) {
      vec3 n = normalize(axis);
      vec3 t = normalize(cross(vec3(0,1,0), n));
      vec2 p = vec2(dot(r,t), dot(r,cross(n,t))) / max(.02,dot(r,n));
      p = mat2(cos(roll),sin(roll),-sin(roll),cos(roll)) * p;
      vec2 d = abs(p) - extent;
      float sdf = length(max(d,0.0)) + min(max(d.x,d.y),0.0);
      return step(.01,dot(r,n)) * (1.0-smoothstep(-blur,blur,sdf));
    }
    vec3 sampleEnv(vec3 r, float rough) {
      float c = cos(uLight), s = sin(uLight);
      r.xy = mat2(c,-s,s,c) * r.xy;
      float blur = .025 + rough*rough*.85;
      vec3 env = mix(vec3(.045,.052,.067),vec3(.38,.40,.46),smoothstep(-.8,1.0,r.y));
      env += 3.8*vec3(1.0,.96,.86)*panel(r,vec3(-.70,.20,.78),vec2(.23,.73),blur,.55);
      env += 2.5*vec3(.94,.97,1)*panel(r,vec3(.03,1,.26),vec2(.85,.085),blur,-.15);
      env += 1.4*vec3(1,.60,.28)*panel(r,vec3(-1,-.3,-.4),vec2(.38,.65),blur,.2);
      env += 2.4*vec3(.56,.73,1)*panel(r,vec3(.94,.26,-.16),vec2(.11,.8),blur,-.32);
      return env;
    }
    vec3 fresnel(float cosine, vec3 f0) {
      return f0 + (1.0-f0)*pow(1.0-clamp(cosine,0.0,1.0),5.0);
    }
    // Anisotropic Trowbridge-Reitz distribution and height-correlated Smith G.
    vec3 cookTorrance(vec3 N, vec3 T, vec3 B, vec3 V, vec3 L, vec3 f0,
                      float rough, float metal) {
      vec3 H = normalize(V+L);
      float nv = max(dot(N,V),.001), nl = max(dot(N,L),0.0);
      float ax = rough*rough*(1.0+.65*metal), ay = rough*rough/(1.0+.65*metal);
      vec3 h = vec3(dot(T,H)/ax,dot(B,H)/ay,max(dot(N,H),0.0));
      float D = 1.0/(3.14159*ax*ay*pow(dot(h,h),2.0)+1e-8);
      float gv = length(vec3(ax*dot(T,V),ay*dot(B,V),nv));
      float gl = length(vec3(ax*dot(T,L),ay*dot(B,L),nl));
      return fresnel(dot(V,H),f0)*D*nl*.5/max(nl*gv+nv*gl,.0001);
    }
    vec3 displayColor(vec3 linear) {
      // Filmic shoulder in linear light, followed by display encoding.
      vec3 x = max(vec3(0),linear);
      return pow(clamp(x*(2.51*x+.03)/(x*(2.43*x+.59)+.14),0.0,1.0),vec3(1.0/2.2));
    }
    float relief(vec2 uv, vec2 dx, vec2 dy) {
      return dot(textureGrad(uMetal,uv,dx,dy).rg,vec2(.75,.35));
    }
    float interior(vec2 uv, vec2 dx, vec2 dy) {
      // One physical hole cuts both faces, even with artwork on only one side.
      const vec2 mirror = vec2(-1,1);
      return min(textureGrad(uMetal,uv,dx,dy).b,
                 textureGrad(uOpposite,vec2(1.0-uv.x,uv.y),dx*mirror,dy*mirror).b);
    }
    vec3 laminate(float depth, float along, vec2 footprint, float light) {
      float phase = depth*7.0;
      float weave = cos(6.283*phase)*exp(-28.0*footprint.x);
      float fibers = sin(along*6.0)*exp(-footprint.y*3.0);
      vec3 core = mix(vec3(.105,.060,.024),vec3(.29,.205,.093),.5+.32*weave+.12*fibers);
      float lip = 1.0-smoothstep(.015,.085,min(depth,1.0-depth));
      return mix(core,vec3(.48,.29,.13),lip*.8)*light;
    }
    void main() {
      vec3 V = normalize(vec3(0,0,uDistance)-vWorld);
      vec3 N = normalize(vNormal);
      vec2 key = mat2(cos(uLight),sin(uLight),-sin(uLight),cos(uLight))*vec2(-.70,.20);
      vec3 L = normalize(vec3(key,.78));
      if (uSide == 0.0) {
        float along = dot(vLocal.xy,vec2(.83,.55))*max(uSizeMm.x,uSizeMm.y)*.5;
        vec3 edge = laminate(vUV.y,along,fwidth(vec2(vUV.y,along)),.55+.85*max(dot(N,L),0.0));
        if (vUV.x > .5) {
          edge = vec3(.74,.36,.105)*(.16+.52*max(dot(N,L),0.0)+sampleEnv(reflect(-V,N),.28));
        }
        float bevel = pow(abs(2.0*vUV.y-1.0),12.0);
        vec3 bevelN = normalize(N + uRotation[2]*(2.0*vUV.y-1.0)*bevel);
        edge += (.025+.14*bevel)*sampleEnv(reflect(-V,bevelN),.38);
        color = vec4(displayColor(edge),1);
        return;
      }
      vec3 T = uRotation[0]*uSide, B = -uRotation[1];
      vec2 dx = dFdx(vUV), dy = dFdy(vUV);
      vec2 texel = 1.0/vec2(textureSize(uMetal,0));
      vec2 probe = max(texel, max(abs(dx),abs(dy)));
      float coverage = uThicknessMm > 0.0 ? interior(vUV,dx,dy) : 1.0;
      if (coverage < .35) {
        // Trace only inside the aperture. A ray that clears the entire slab
        // sees the studio; an oblique ray can instead meet the drilled barrel.
        vec2 travel = -vec2(dot(V,T),dot(V,B))*uThicknessMm /
                      (max(.0001,dot(N,V))*uSizeMm);
        if (length(travel*uSizeMm)<.002) discard;
        vec2 pixelSpan = max(vec2(textureSize(uMetal,0)),vec2(textureSize(uOpposite,0)));
        int steps = int(clamp(ceil(length(travel*pixelSpan)),2.0,48.0));
        float hit = -1.0;
        for (int i=1; i<=48; ++i) {
          if (i>steps) break;
          float depth = float(i)/float(steps);
          vec2 at = vUV+travel*depth;
          if (any(lessThan(at,vec2(0))) || any(greaterThan(at,vec2(1)))) break;
          if (interior(at,dx,dy)>=.35) {
            float lo = depth-1.0/float(steps), hi = depth;
            for (int j=0;j<4;++j) {
              float mid = .5*(lo+hi);
              if (interior(vUV+travel*mid,dx,dy)<.35) lo=mid; else hi=mid;
            }
            hit = hi;
            break;
          }
        }
        if (hit<0.0) discard;
        vec2 pixelMm = (abs(dx)+abs(dy))*uSizeMm;
        vec2 footprint = vec2(length(pixelMm)/max(.001,length(travel*uSizeMm)),length(pixelMm));
        vec3 bore = laminate(hit,dot((vUV+travel*hit)*uSizeMm,vec2(.71)),footprint,.76-.44*hit);
        color = vec4(displayColor(bore),1);
        return;
      }
      vec2 gx = vec2(probe.x,0), gy = vec2(0,probe.y);
      vec2 slope = .035 * vec2(relief(vUV+gx,dx,dy)-relief(vUV-gx,dx,dy),
                               relief(vUV+gy,dx,dy)-relief(vUV-gy,dx,dy))/(2.0*probe*uSizeMm);
      N = normalize(N - T*clamp(slope.x,-.5,.5) - B*clamp(slope.y,-.5,.5));
      T = normalize(T-N*dot(T,N));
      B = normalize(cross(N,T));
      vec3 map = textureGrad(uMetal,vUV,dx,dy).rgb;
      float metal = map.r, rough = mix(.52,.19,metal);
      vec4 ink = textureGrad(uAlbedo,vUV,dx,dy);
      vec3 base = pow(uHasAlbedo ? mix(uMaskColor,ink.rgb,ink.a) : uMaskColor,vec3(2.2));
      vec3 f0 = mix(vec3(.035),uF0,metal);
      float nv = max(0.0,dot(N,V)), nl = max(0.0,dot(N,L));
      vec3 R = reflect(-V,N);
      vec3 env = sampleEnv(R,rough);
      // Two tangent-offset taps elongate the studio reflection along the grain.
      env = mix(env,.5*(sampleEnv(normalize(R+.08*T),rough)+sampleEnv(normalize(R-.08*T),rough)),.52*metal);
      vec3 F = fresnel(nv,f0);
      vec3 lit = base*(1.0-metal)*(1.0-F)*(.58+.50*nl);
      lit += env*F*mix(.33,.95,metal) + .46*cookTorrance(N,T,B,V,L,f0,rough,metal);
      lit = mix(lit*.55+uF0*.042,lit,smoothstep(.35,.75,coverage));
      color = vec4(displayColor(lit),1);
    }`;

  const skyVertex = `#version 300 es
    out vec2 p;
    void main() {
      p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2)*2.0-1.0;
      gl_Position = vec4(p,0,1);
    }`;
  const skyFragment = `#version 300 es
    precision highp float;
    in vec2 p;
    out vec4 color;
    void main() {
      color = vec4(mix(vec3(11,13,19),vec3(7,8,12),smoothstep(.05,1.2,length(p)))/255.0,1);
    }`;

  function program(gl, vs, fs) {
    const result = gl.createProgram(), shaders = [];
    try {
      for (const [type, source] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]) {
        const shader = gl.createShader(type);
        shaders.push(shader);
        gl.shaderSource(shader,source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
        gl.attachShader(result,shader);
      }
      gl.linkProgram(result);
      if (!gl.getProgramParameter(result,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(result));
      return result;
    } catch (error) {
      gl.deleteProgram(result);
      throw error;
    } finally {
      for (const shader of shaders) gl.deleteShader(shader);
    }
  }

  const epsilon = 1e-9;
  const cross = (start,end,point) => (end.x-start.x)*(point.y-start.y)-(end.y-start.y)*(point.x-start.x);
  const samePoint = (left,right) => Math.abs(left.x-right.x)<epsilon && Math.abs(left.y-right.y)<epsilon;
  const nextPoint = (ring,index) => ring[(index+1)%ring.length];

  function orientedRing(points,outer) {
    const ring = points.filter((point,index) => !samePoint(point,nextPoint(points,index)));
    const area = ring.reduce((sum,point,index) => sum+cross(ring[0],point,nextPoint(ring,index)),0);
    if (!Number.isFinite(area) || Math.abs(area)<epsilon) return [];
    return (area>0)===outer ? ring : ring.reverse();
  }

  function strictlyInside(point,ring) {
    let inside = false;
    for (let index=0;index<ring.length;index++) {
      const start = ring[index], end = nextPoint(ring,index);
      const turn = cross(start,end,point);
      if (Math.abs(turn)<epsilon && (point.x-start.x)*(point.x-end.x)<=epsilon &&
          (point.y-start.y)*(point.y-end.y)<=epsilon) return false;
      if ((start.y>point.y)!==(end.y>point.y) && (turn>0)===(end.y>start.y)) inside = !inside;
    }
    return inside;
  }

  function intersects(first,second) {
    return first.some((start,index) => {
      const end = nextPoint(first,index);
      return second.some((from,offset) => {
        const to = nextPoint(second,offset);
        if (Math.max(start.x,end.x)<Math.min(from.x,to.x) || Math.min(start.x,end.x)>Math.max(from.x,to.x) ||
            Math.max(start.y,end.y)<Math.min(from.y,to.y) || Math.min(start.y,end.y)>Math.max(from.y,to.y)) return false;
        return cross(start,end,from)*cross(start,end,to)<=0 && cross(from,to,start)*cross(from,to,end)<=0;
      });
    });
  }

  function triangulate(outer,holes) {
    const polygon = outer.slice(), triangles = [];
    const bridges = holes.map(ring => ({ring,tip:ring.reduce((best,point) => point.x>best.x ? point : best)}));
    for (const {ring,tip} of bridges.sort((left,right) => right.tip.x-left.tip.x)) {
      let distance = Infinity, edge = -1;
      for (let index=0;index<polygon.length;index++) {
        const start = polygon[index], end = nextPoint(polygon,index);
        if (start.y>tip.y || end.y<=tip.y) continue;
        const hit = start.x+(tip.y-start.y)*(end.x-start.x)/(end.y-start.y);
        if (hit>tip.x && hit-tip.x<distance) {
          distance = hit-tip.x;
          edge = index;
        }
      }
      if (edge<0) throw Error('无法连接异形板镂空边界');
      const hit = {x:tip.x+distance,y:tip.y};
      if (!samePoint(hit,polygon[edge])) {
        edge++;
        if (!samePoint(hit,polygon[edge%polygon.length])) polygon.splice(edge,0,hit);
        edge %= polygon.length;
      }
      const offset = ring.indexOf(tip);
      polygon.splice(edge+1,0,...ring.slice(offset),...ring.slice(0,offset+1),polygon[edge]);
    }
    let cursor = 0, skipped = 0;
    while (polygon.length>=3) {
      const index = cursor%polygon.length;
      const prev = polygon[(index+polygon.length-1)%polygon.length];
      const point = polygon[index], next = nextPoint(polygon,index);
      const turn = cross(prev,point,next);
      if (turn < -epsilon || (turn>epsilon && polygon.some(candidate =>
        !samePoint(candidate,prev) && !samePoint(candidate,point) && !samePoint(candidate,next) &&
        cross(prev,point,candidate)>=-epsilon && cross(point,next,candidate)>=-epsilon && cross(next,prev,candidate)>=-epsilon))) {
        if (++skipped>=polygon.length) throw Error('异形板轮廓无法剖分，请检查交叉或重叠边界');
        cursor = index+1;
        continue;
      }
      if (turn>epsilon) triangles.push([prev,point,next]);
      polygon.splice(index,1);
      skipped = 0;
      cursor = index ? index-1 : 0;
    }
    return triangles;
  }

  function boardMesh({widthMm,heightMm,thicknessMm,cornerRadiusMm,geometry}) {
    let outline = [], windows = [], drills = [];
    if (geometry) {
      if (typeof geometry === 'string') {
        [outline,windows,drills] = JSON.parse(geometry);
      } else {
        outline = geometry.outline_mm || [];
        windows = geometry.cutouts_mm || [];
        drills = geometry.holes || [];
      }
    }
    const scale = 2/Math.max(widthMm,heightMm), halfT = thicknessMm*scale/2;
    const mapPoint = ([horizontal,vertical]) => ({x:horizontal-widthMm/2,y:heightMm/2-vertical});
    const boundary = outline.map(mapPoint);
    if (!boundary.length) {
      const radius = Math.min(cornerRadiusMm,widthMm/2,heightMm/2);
      for (let quarter=0;quarter<4;quarter++) {
        const centerX = [1,-1,-1,1][quarter]*(widthMm/2-radius);
        const centerY = [1,1,-1,-1][quarter]*(heightMm/2-radius);
        for (let step=0;step<=(radius ? 16 : 0);step++) {
          const angle = (quarter+step/16)*Math.PI/2;
          boundary.push({x:centerX+radius*Math.cos(angle),y:centerY+radius*Math.sin(angle)});
        }
      }
    }
    const outer = orientedRing(boundary,true), holes = [], barrels = new Set();
    if (!outer.length) throw Error('无效的异形板外轮廓');
    function addHole(points,plated) {
      const ring = orientedRing(points,false);
      if (!ring.length || !ring.every(point => strictlyInside(point,outer)) || intersects(ring,outer)) return;
      if (holes.some(other => intersects(ring,other) || strictlyInside(ring[0],other) || strictlyInside(other[0],ring))) return;
      holes.push(ring);
      if (plated) barrels.add(ring);
    }
    for (const windowRing of windows) addHole(windowRing.map(mapPoint),false);
    for (const drill of drills) {
      const center = mapPoint([drill.x_mm,drill.y_mm]), radius = drill.diameter_mm/2;
      if (!(radius>0)) continue;
      addHole(Array.from({length:24},(_,index) => {
        const angle = index*Math.PI/12;
        return {x:center.x+radius*Math.cos(angle),y:center.y+radius*Math.sin(angle)};
      }),Boolean(drill.plated_gold_ring));
    }
    const triangles = triangulate(outer,holes), data = [], parts = [];
    for (const side of [1,-1]) {
      const first = data.length/8;
      for (const triangle of triangles) {
        for (const index of side===1 ? [0,1,2] : [0,2,1]) {
          const point = triangle[index];
          data.push(point.x*scale,point.y*scale,halfT*side,0,0,side,.5+side*point.x/widthMm,.5-point.y/heightMm);
        }
      }
      parts.push({first,count:data.length/8-first});
    }
    const first = data.length/8;
    for (const ring of [outer,...holes]) {
      const normals = ring.map((start,index) => {
        const end = nextPoint(ring,index), length = Math.hypot(end.x-start.x,end.y-start.y);
        return [(end.y-start.y)/length,(start.x-end.x)/length];
      });
      function smooth(current,neighbor) {
        if (current[0]*neighbor[0]+current[1]*neighbor[1]<.85) return current;
        const horizontal = current[0]+neighbor[0], vertical = current[1]+neighbor[1];
        const length = Math.hypot(horizontal,vertical);
        return [horizontal/length,vertical/length];
      }
      for (let index=0;index<ring.length;index++) {
        const start = ring[index], end = nextPoint(ring,index);
        const from = smooth(normals[index],normals[(index+ring.length-1)%ring.length]);
        const to = smooth(normals[index],nextPoint(normals,index));
        for (const [point,side] of [[start,-1],[end,-1],[end,1],[start,-1],[end,1],[start,1]]) {
          data.push(point.x*scale,point.y*scale,halfT*side,...(point===start ? from : to),0,Number(barrels.has(ring)),(side+1)/2);
        }
      }
    }
    parts.push({first,count:data.length/8-first});
    return {vertices:new Float32Array(data),parts,visualThickness:thicknessMm};
  }

  class GoldTrace3D {
    constructor(canvas, {onTelemetry} = {}) {
      if (!canvas || typeof canvas.getContext !== 'function') throw TypeError('Expected a canvas');
      this.canvas = canvas;
      this.telemetry = onTelemetry;
      this.spec = {widthMm:80,heightMm:98,thicknessMm:1.6,cornerRadiusMm:3,finish:'enig',maskColor:'black',backMaskColor:'black'};
      this.sources = {};
      this.yaw = -22;
      this.pitch = 14;
      this.distance = this.targetDistance = HOME_DISTANCE;
      this.light = this.targetLight = 35;
      this.spinX = this.spinY = 0;
      this.pointers = new Map();
      this.events = new AbortController();
      this.running = false;
      this.disposed = false;
      this.frame = 0;
      this.tick = time => this._tick(time);
      this.savedTouch = canvas.style.touchAction;
      this.intrinsicStyles = {};
      this.gl = canvas.getContext('webgl2',{alpha:false,depth:true,antialias:true});
      this._listen(canvas,'webglcontextlost',e => {
        e.preventDefault();
        this.lost = true;
        cancelAnimationFrame(this.frame);
        this.frame = 0;
        this._release(false);
      });
      this._listen(canvas,'webglcontextrestored',() => {
        this.lost = false;
        this._initialize();
        this._request();
      });
      if (this.gl) {
        this._initialize();
        this._bindControls();
        canvas.style.touchAction = 'none';
      } else {
        this.flat = canvas.getContext('2d');
      }
      this._listen(window,'resize',() => this.resize());
      if (typeof ResizeObserver !== 'undefined') {
        this.observer = new ResizeObserver(() => this.resize());
        this.observer.observe(canvas);
      }
      this.resize();
      this.start();
    }

    _listen(target,type,listener,options={}) {
      target.addEventListener(type,listener,{...options,signal:this.events.signal});
    }

    _notice() {
      if (this.notice) return;
      this.notice = document.createElement('span');
      this.notice.setAttribute('role','status');
      this.notice.textContent = '3D 预览需要 WebGL 2，请启用浏览器硬件加速。';
      this.canvas.after(this.notice);
    }

    _initialize() {
      const gl = this.gl;
      try {
        this.sky = program(gl,skyVertex,skyFragment);
        this.surface = program(gl,vertex,fragment);
        this.u = {};
        for (const name of ['Rotation','Projection','Distance','Albedo','Metal','Opposite','F0','MaskColor',
          'SizeMm','ThicknessMm','Light','Side','HasAlbedo']) {
          this.u[name] = gl.getUniformLocation(this.surface,'u'+name);
        }
        this.vao = gl.createVertexArray();
        this.buffer = gl.createBuffer();
        gl.bindVertexArray(this.vao);
        gl.bindBuffer(gl.ARRAY_BUFFER,this.buffer);
        [3,3,2].forEach((size,index) => {
          gl.enableVertexAttribArray(index);
          gl.vertexAttribPointer(index,size,gl.FLOAT,false,32,index*12);
        });
        gl.bindVertexArray(null);
        this.aniso = gl.getExtension('EXT_texture_filter_anisotropic');
        this.maxAniso = this.aniso ? gl.getParameter(this.aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) : 1;
        this.maxTexture = gl.getParameter(gl.MAX_TEXTURE_SIZE);
        this.textures = {};
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,false);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL,false);
        gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL,gl.NONE);
        for (const key of SLOTS) this.textures[key] = this._texture(key,this.sources[key]);
        this._rebuild();
        gl.useProgram(this.surface);
        gl.uniform1i(this.u.Albedo,0);
        gl.uniform1i(this.u.Metal,1);
        gl.uniform1i(this.u.Opposite,2);
        this.notice?.remove();
        this.notice = null;
      } catch (error) {
        this._release(true);
        this._notice();
        console.error('GoldTrace3D:',error);
      }
    }

    _texture(key,source) {
      const gl = this.gl;
      if (source) {
        const w = source.naturalWidth ?? source.width, h = source.naturalHeight ?? source.height;
        if (!(w>0 && h>0) || Math.max(w,h)>this.maxTexture) {
          throw RangeError(key+' must be decoded and fit MAX_TEXTURE_SIZE ('+this.maxTexture+')');
        }
      }
      const texture = gl.createTexture();
      try {
        gl.bindTexture(gl.TEXTURE_2D,texture);
        if (source) gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,source);
        else {
          const pixel = key.endsWith('MetalImg') ? [0,0,255,255] : [255,255,255,255];
          gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(pixel));
        }
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
        if (this.aniso) gl.texParameterf(gl.TEXTURE_2D,this.aniso.TEXTURE_MAX_ANISOTROPY_EXT,this.maxAniso);
        gl.generateMipmap(gl.TEXTURE_2D);
        const error = gl.getError();
        if (error!==gl.NO_ERROR) throw Error(key+' texture upload failed (WebGL '+error+')');
        return texture;
      } catch (error) {
        gl.deleteTexture(texture);
        throw error;
      }
    }

    _rebuild(spec=this.spec) {
      try {
        const mesh = boardMesh(spec);
        this.parts = mesh.parts;
        this.visualThickness = mesh.visualThickness;
        this.gl.bindBuffer(this.gl.ARRAY_BUFFER,this.buffer);
        this.gl.bufferData(this.gl.ARRAY_BUFFER,mesh.vertices,this.gl.STATIC_DRAW);
      } catch (err) {
        console.warn('3D 几何构建失败，回退至圆角矩形板框：', err);
        if (spec.geometry) {
          const fallback = {...spec, geometry:null};
          const mesh = boardMesh(fallback);
          this.parts = mesh.parts;
          this.visualThickness = mesh.visualThickness;
          this.gl.bindBuffer(this.gl.ARRAY_BUFFER,this.buffer);
          this.gl.bufferData(this.gl.ARRAY_BUFFER,mesh.vertices,this.gl.STATIC_DRAW);
        } else {
          throw err;
        }
      }
    }

    setBoardGeometry(board) {
      const geo = board.outline_mm?.length || board.cutouts_mm?.length || board.holes?.length
        ? {outline_mm:board.outline_mm || [], cutouts_mm:board.cutouts_mm || [], holes:board.holes || []}
        : null;
      this.setBoardSpec({widthMm:board.width_mm,heightMm:board.height_mm,
        thicknessMm:board.thickness_mm ?? 1.6,cornerRadiusMm:board.corner_radius_mm ?? 0,
        geometry:geo});
    }

    setBoardSpec(options={}) {
      if (this.disposed) return;
      const next = {...this.spec};
      for (const key of ['widthMm','heightMm','thicknessMm','cornerRadiusMm']) {
        if (options[key]===undefined) continue;
        const n = options[key];
        if (!Number.isFinite(n) || (key==='cornerRadiusMm' ? n<0 : n<=0)) throw RangeError(key);
        next[key] = n;
      }
      let geoChanged = false;
      if (options.geometry !== undefined) {
        const g = options.geometry;
        if (g === null) {
          geoChanged = this.spec.geometry !== null;
          next.geometry = null;
        } else if (typeof g === 'string') {
          geoChanged = g !== this.spec.geometry;
          next.geometry = g;
        } else {
          const key = (g.outline_mm?.length || 0) + ':' + (g.cutouts_mm?.length || 0) + ':' + (g.holes?.length || 0);
          geoChanged = g !== this.spec.geometry || key !== this.spec._geoKey;
          next._geoKey = key;
          next.geometry = g;
        }
      }
      const changed = geoChanged || ['widthMm','heightMm','thicknessMm','cornerRadiusMm'].some(key => next[key]!==this.spec[key]);
      if (options.finish!==undefined) {
        if (!Object.hasOwn(FINISH,options.finish)) throw RangeError('Unknown finish');
        next.finish = options.finish;
      }
      for (const mkey of ['maskColor','backMaskColor']) {
        if (options[mkey]===undefined) continue;
        if (!Object.hasOwn(MASK,options[mkey]) && !/^#(?:[0-9a-f]{3}|[0-9a-f]{6})$/i.test(options[mkey])) {
          throw RangeError('Expected a mask color name or hex color');
        }
        next[mkey] = options[mkey];
      }
      if (changed && this.surface) this._rebuild(next);
      this.spec = next;
      this._request();
    }

    // Omitted slots keep their content; null clears a slot. Keep supplied
    // sources readable until replaced if automatic context restoration is needed.
    setTextures(images={}) {
      if (this.disposed) return;
      const keys = SLOTS.filter(key => images[key]!==undefined);
      if (this.surface) {
        const pending = {};
        try {
          for (const key of keys) pending[key] = this._texture(key,images[key]);
        } catch (error) {
          for (const texture of Object.values(pending)) this.gl.deleteTexture(texture);
          throw error;
        }
        for (const key of keys) {
          this.gl.deleteTexture(this.textures[key]);
          this.textures[key] = pending[key];
        }
      }
      for (const key of keys) this.sources[key] = images[key];
      this._request();
    }

    setFinish(name) { this.setBoardSpec({finish:name}); }

    setLightAngle(deg) {
      if (!Number.isFinite(deg)) return;
      this.targetLight = this.light+shortest(deg-this.light);
      this._request();
    }

    setAutoRotate(enabled) {
      this.auto = Boolean(enabled);
      this._request();
    }

    setPresetView(preset) {
      if (preset==='flip') {
        const yaw = this.transition?.toYaw ?? this.yaw;
        preset = Math.cos(yaw*RAD)>=0 ? 'back' : 'front';
      }
      const angles = {front:[0,0],back:[180,0],hero:[-22,14]};
      if (!Object.hasOwn(angles,preset) || this.disposed) return;
      const [yaw,pitch] = angles[preset];
      let delta = shortest(yaw-this.yaw);
      if (Math.abs(delta+180)<1e-6) delta = 180;
      this.spinX = this.spinY = 0;
      this.transition = {yaw:this.yaw,pitch:this.pitch,toYaw:this.yaw+delta,toPitch:pitch,elapsed:0};
      if (preset==='hero') this.targetDistance = HOME_DISTANCE;
      this._request();
    }

    _bindControls() {
      const canvas = this.canvas, points = this.pointers;
      const span = () => {
        const [a,b] = points.values();
        return Math.hypot(b.x-a.x,b.y-a.y);
      };
      this._listen(canvas,'pointerdown',e => {
        if (e.button!==0 || points.size>=2) return;
        canvas.setPointerCapture(e.pointerId);
        points.set(e.pointerId,{x:e.clientX,y:e.clientY,time:e.timeStamp});
        this.spinX = this.spinY = 0;
        this.transition = null;
      });
      this._listen(canvas,'pointermove',e => {
        const prev = points.get(e.pointerId);
        if (!prev) return;
        const pair = points.size===2, before = pair ? span() : 0;
        const dx = e.clientX-prev.x, dy = e.clientY-prev.y;
        points.set(e.pointerId,{x:e.clientX,y:e.clientY,time:e.timeStamp});
        if (pair) {
          const after = span();
          if (before>1 && after>1) this.targetDistance = clamp(this.targetDistance*before/after,1.4,5.5);
        } else {
          const gain = 180/Math.max(180,Math.min(canvas.clientWidth,canvas.clientHeight));
          const dt = clamp((e.timeStamp-prev.time)/1000,.008,.08);
          this.yaw += dx*gain;
          this.pitch = clamp(this.pitch+dy*gain,-78,78);
          this.spinX = clamp(dx*gain/dt,-260,260);
          this.spinY = clamp(dy*gain/dt,-180,180);
        }
        this._request();
      });
      const release = e => {
        const prev = points.get(e.pointerId);
        if (!prev) return;
        points.delete(e.pointerId);
        if (e.type!=='pointerup' || e.timeStamp-prev.time>90) this.spinX = this.spinY = 0;
        if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
        this._request();
      };
      for (const type of ['pointerup','pointercancel','lostpointercapture']) this._listen(canvas,type,release);
      this._listen(canvas,'wheel',e => {
        e.preventDefault();
        const unit = e.deltaMode===1 ? 16 : e.deltaMode===2 ? canvas.clientHeight : 1;
        this.targetDistance = clamp(this.targetDistance*Math.exp(clamp(e.deltaY*unit,-500,500)*.0015),1.4,5.5);
        this._request();
      },{passive:false});
      this._listen(canvas,'dblclick',() => this.setPresetView('hero'));
    }

    resize() {
      if (this.disposed) return;
      const c = this.canvas, dpr = Math.min(window.devicePixelRatio || 1,2);
      const w = c.clientWidth, h = c.clientHeight;
      if (!w || !h) return;
      const width = Math.max(1,Math.round(w*dpr)), height = Math.max(1,Math.round(h*dpr));
      if (c.width===width && c.height===height) return;
      c.width = width;
      c.height = height;
      // Bare canvases derive their CSS size from their backing buffer. Avoid a
      // ResizeObserver/DPR feedback loop without pinning CSS-sized viewports.
      for (const [key,size,actual] of [['width',w,c.clientWidth],['height',h,c.clientHeight]]) {
        if (Math.abs(size-actual)>1 && !c.style[key]) {
          this.intrinsicStyles[key] = size+'px';
          c.style[key] = this.intrinsicStyles[key];
        }
      }
      this._request();
    }

    start() {
      if (this.disposed || this.running) return;
      this.running = true;
      this._request();
    }

    stop() {
      this.running = false;
      cancelAnimationFrame(this.frame);
      this.frame = 0;
      this.lastTime = null;
    }

    _request() {
      if (this.running && !this.lost && !this.disposed && !this.frame) this.frame = requestAnimationFrame(this.tick);
    }

    _tick(time) {
      this.frame = 0;
      const dt = this.lastTime==null ? 1/60 : clamp((time-this.lastTime)/1000,0,.08);
      this.lastTime = time;
      if (!this.surface) {
        if (this.flat) {
          const {width:w,height:h} = this.canvas;
          this.flat.fillStyle = '#0b0d13';
          this.flat.fillRect(0,0,w,h);
          const scale = Math.min(w/this.spec.widthMm,h/this.spec.heightMm)*.86;
          const bw = this.spec.widthMm*scale, bh = this.spec.heightMm*scale;
          const artwork = this.sources.topAlbedoImg;
          if (artwork) this.flat.drawImage(artwork,(w-bw)/2,(h-bh)/2,bw,bh);
          const fontSize = Math.max(11,Math.min(18,w/22)), y = artwork ? h-fontSize : h/2;
          this.flat.fillStyle = '#0b0d13';
          this.flat.fillRect(0,y-fontSize,w,fontSize*1.5);
          this.flat.fillStyle = '#d6c6a5';
          this.flat.textAlign = 'center';
          this.flat.font = fontSize+'px sans-serif';
          this.flat.fillText('3D 预览需要 WebGL 2',w/2,y);
        }
        this.lastTime = null;
        return;
      }
      const t = this.transition;
      if (t) {
        t.elapsed += dt;
        const k = 1-Math.pow(1-clamp(t.elapsed/.48,0,1),3);
        this.yaw = t.yaw+(t.toYaw-t.yaw)*k;
        this.pitch = t.pitch+(t.toPitch-t.pitch)*k;
        if (k===1) this.transition = null;
      } else if (!this.pointers.size) {
        const damping = Math.exp(-7*dt), travel = (1-damping)/7;
        this.yaw += this.spinX*travel+(this.auto ? 8*dt : 0);
        this.pitch = clamp(this.pitch+this.spinY*travel,-78,78);
        this.spinX *= damping;
        this.spinY *= damping;
        if (Math.abs(this.spinX)<.08) this.spinX = 0;
        if (Math.abs(this.spinY)<.08) this.spinY = 0;
      }
      const ease = 1-Math.exp(-15*dt);
      this.distance += (this.targetDistance-this.distance)*ease;
      this.light += (this.targetLight-this.light)*ease;
      if (Math.abs(this.targetDistance-this.distance)<.0003) this.distance = this.targetDistance;
      if (Math.abs(this.targetLight-this.light)<.015) this.light = this.targetLight;
      this._draw();
      const moving = this.transition || (!this.pointers.size && (this.auto || this.spinX || this.spinY)) ||
                     this.distance!==this.targetDistance || this.light!==this.targetLight;
      if (moving) this._request(); else this.lastTime = null;
      const yaw = shortest(this.yaw);
      this.telemetry?.({yaw:yaw===-180 ? 180 : yaw,pitch:this.pitch,zoom:HOME_DISTANCE/this.distance,
        side:Math.cos(this.yaw*RAD)>=0 ? 'front' : 'back'});
    }

    _draw() {
      const gl = this.gl, u = this.u;
      const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
      if (!w || !h) return;
      gl.viewport(0,0,w,h);
      gl.disable(gl.BLEND);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.CULL_FACE);
      gl.bindVertexArray(null);
      gl.useProgram(this.sky);
      gl.drawArrays(gl.TRIANGLES,0,3);
      gl.enable(gl.CULL_FACE);
      gl.enable(gl.DEPTH_TEST);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.useProgram(this.surface);
      gl.bindVertexArray(this.vao);
      const cy = Math.cos(this.yaw*RAD), sy = Math.sin(this.yaw*RAD);
      const cp = Math.cos(this.pitch*RAD), sp = Math.sin(this.pitch*RAD);
      gl.uniformMatrix3fv(u.Rotation,false,[cy,sp*sy,-cp*sy, 0,cp,sp, sy,-sp*cy,cp*cy]);
      gl.uniform2f(u.Projection,2.58*Math.min(1,h/w),2.58*Math.min(1,w/h));
      gl.uniform1f(u.Distance,this.distance);
      gl.uniform1f(u.Light,this.light*RAD);
      gl.uniform2f(u.SizeMm,this.spec.widthMm,this.spec.heightMm);
      gl.uniform1f(u.ThicknessMm,this.spec.geometry ? 0 : this.visualThickness);
      gl.uniform3fv(u.F0,FINISH[this.spec.finish]);
      const uploadMaskColor = colorName => {
        let hex = (MASK[colorName] || colorName || MASK.black).slice(1);
        if (hex.length===3) hex = [...hex].map(c => c+c).join('');
        gl.uniform3fv(u.MaskColor,[0,2,4].map(i => parseInt(hex.slice(i,i+2),16)/255));
      };
      uploadMaskColor(this.spec.maskColor);
      for (const [i,side] of [1,-1,0].entries()) {
        gl.uniform1f(u.Side,side);
        if (side) {
          const front = side===1, albedo = front ? SLOTS[0] : SLOTS[2];
          uploadMaskColor(front ? this.spec.maskColor : (this.spec.backMaskColor || this.spec.maskColor));
          const keys = [albedo,front?SLOTS[1]:SLOTS[3],front?SLOTS[3]:SLOTS[1]];
          keys.forEach((key,unit) => {
            gl.activeTexture(gl.TEXTURE0+unit);
            gl.bindTexture(gl.TEXTURE_2D,this.textures[key]);
          });
          gl.uniform1i(u.HasAlbedo,Boolean(this.sources[albedo]));
        }
        gl.drawArrays(gl.TRIANGLES,this.parts[i].first,this.parts[i].count);
      }
      gl.bindVertexArray(null);
    }

    _release(remove) {
      const gl = this.gl;
      if (remove && gl) {
        gl.useProgram(null);
        for (const texture of Object.values(this.textures || {})) gl.deleteTexture(texture);
        gl.deleteBuffer(this.buffer || null);
        gl.deleteVertexArray(this.vao || null);
        gl.deleteProgram(this.surface || null);
        gl.deleteProgram(this.sky || null);
      }
      this.textures = this.buffer = this.vao = this.surface = this.sky = null;
    }

    dispose() {
      if (this.disposed) return;
      this.disposed = true;
      this.stop();
      this.observer?.disconnect();
      this.events.abort();
      for (const id of this.pointers.keys()) {
        if (this.canvas.hasPointerCapture(id)) this.canvas.releasePointerCapture(id);
      }
      this.pointers.clear();
      this._release(!this.lost);
      this.sources = {};
      this.notice?.remove();
      if (this.gl) this.canvas.style.touchAction = this.savedTouch;
      for (const [key,value] of Object.entries(this.intrinsicStyles)) {
        if (this.canvas.style[key]===value) this.canvas.style[key] = '';
      }
      this.telemetry = null;
    }
  }

  window.GoldTrace3D = GoldTrace3D;
})();
