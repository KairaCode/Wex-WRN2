/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
/* qwen38_wex.h -- Qwen3.8's routed experts as MXFP4 records: the AMD Quark checkpoint
 * (amd/Qwen3.8-Flash-Next-Quark-MXFP4) read from a WEX1 container written by
 * tools/repack_q38_mxfp4_wex.py, from a WNR3 container built from it (tools/build_nr3.py),
 * or straight from the Quark shards.
 *
 * Included once by qwen38_core.h after the int4 sidecar's attach. It fills the same
 * Q38Int4Experts index with x->mx = 1, so the RAM LRU, the parallel batch loader, the
 * RAM plan and the MTP split (the head keeps the snapshot's FP8 experts) take its records
 * unchanged. The trunk, the PLE, the shared expert and the MTP head stay the snapshot's.
 *
 * A record is the WEX1 slab, the Quark tensors' bytes unchanged: the E8M0 scales of w1, w2,
 * w3, then their FP4 E2M1 nibbles (w1 = gate_proj, w2 = down_proj, w3 = up_proj; scales
 * [rows, cols/32] and nibbles [rows, cols/2] bytes, low nibble = even column), computed by
 * quant.h's matmul_mxfp4 with f32 activations.
 *
 *   COLI_WEX_PATH=<file>                 the container (WEX1, or WNR3 = WEX3 v3 flag 32); reads
 *                                        are unbuffered and 4096-aligned. A WNR3 record is read
 *                                        into its slab's tail and decoded in place: by the helper
 *                                        kaira_wex_cuda.dll on the GPU (a load wave in one call,
 *                                        feature 32; a single miss through feature 16), else on
 *                                        the CPU (~33 MB/s: a test path)
 *   COLI_WEX_EXTRA_MIRRORS=<dir>[;<dir>]  up to three dirs holding a byte-identical copy under
 *                                        the same file name (a copy that differs is ignored)
 *   COLI_WEX_WEIGHTS=<w0>,<w1>[,...]      read split over primary + mirrors, default equal; an
 *                                        expert always goes to the same drive (hash of layer, expert)
 *   COLI_WEX_STRIPE=1                     with a mirror: a miss read alone (a decode step's lone miss)
 *                                        reads its first part from its hashed drive and the rest from
 *                                        the next one at the same time, cut by COLI_WEX_WEIGHTS on a
 *                                        4096-byte page; default 0 (the A/B switch)
 *   COLI_WEX_ROOT=<64 hex>                pins a WEX4 container's root (tools/wex4_verify prints it):
 *                                        another root, or a container that is not WEX4, is refused
 *   COLI_WEX_VERIFY=1                     WEX4: each record's stored bytes are hashed against the
 *                                        index at their first read (whole and striped reads apart);
 *                                        a mismatch stops the engine. Default 0: no per-record cost
 *   Q38_MXFP4_DIR=<dir>                 the Quark shards themselves, no container (six reads per
 *                                        expert, through the page cache: a check, not the fast path)
 * Either one set is a promise: anything that does not describe this model's experts is
 * refused, never a quiet fall back to FP8. Under COLI_CUDA=1 the CUDA tier takes the
 * decoded records as fmt=7 (qt_init_mxfp4) the way it takes FP8 ones: copied from the RAM
 * slots by qt_note and by the warmstart. COLI_WEX_GPU_DIRECT (deepseek_v4's decode straight
 * into VRAM) has no qwen38 path yet: the tier has no device-buffer fill entry (plan P5). The
 * Vulkan tier has no MXFP4 source; it stays off. */
#ifndef COLI_QWEN38_WEX_H
#define COLI_QWEN38_WEX_H
#include "wex_format.h"
#include "wex_decode.h"
/* One translation unit with qwen38.c: the many Makefile rules that build qwen38.c (the engine
 * and its tests) need no new object for the helper loader and the WNR2/WNR3 CPU decoder.
 * The segment/edge builds link wex_decode.o themselves (SEGMENT_ALL_OBJS): including it there
 * too would define every coli_wex_* symbol twice. */
#ifndef COLI_SEGMENT_ADAPTER
#include "wex_decode.c"
#endif

static void q38_bind_int4_record(Model *m,Slot *slot,uint8_t *record);   /* qwen38_core.h */

/* gate, up, down (the Slot's order) -> the record's matrix w1, w3, w2 */
static const int q38_mx4_matrix[3]={0,2,1};

static int64_t q38_mx4_rows(const Cfg *c,int k){ return k<2?c->inter:c->hidden; }
static int64_t q38_mx4_cols(const Cfg *c,int k){ return k<2?c->hidden:c->inter; }

/* The record's layout for this geometry: where each matrix's scales and nibbles start
 * (indexed by WEX matrix w1, w2, w3), and the slab's raw and 4096-aligned bytes. */
static int64_t q38_mx4_layout(const Cfg *c,int64_t scale_off[3],int64_t weight_off[3],int64_t *raw) {
    static const int slot_of[3]={0,2,1};   /* w1 = gate, w2 = down, w3 = up */
    int64_t sb[3],wb[3],at=0;
    for(int w=0;w<3;w++){
        int k=slot_of[w];int64_t rows=q38_mx4_rows(c,k),cols=q38_mx4_cols(c,k);
        sb[w]=rows*((cols+31)/32);wb[w]=rows*((cols+1)/2);
    }
    for(int w=0;w<3;w++){ if(scale_off)scale_off[w]=at; at+=sb[w]; }
    for(int w=0;w<3;w++){ if(weight_off)weight_off[w]=at; at+=wb[w]; }
    if(raw)*raw=at;
    return (at+WEX_ALIGN-1)/WEX_ALIGN*WEX_ALIGN;
}
static int64_t q38_mx4_record_bytes(const Cfg *c){ return q38_mx4_layout(c,NULL,NULL,NULL); }

static const char *q38_mx4_env(const char *name){ const char *v=getenv(name); return v&&*v?v:NULL; }
/* 1 when the run asked for MXFP4 experts (the preload gate sizes the cache floor by them) */
static int q38_mx4_wanted(void){ return q38_mx4_env("COLI_WEX_PATH")||q38_mx4_env("Q38_MXFP4_DIR"); }

static void q38_mx4_refuse(const char *what,const char *why) {
    fprintf(stderr,"[qwen38] MXFP4 experts %s: %s -- refusing (unset COLI_WEX_PATH / Q38_MXFP4_DIR "
                   "for the snapshot's own experts)\n",what,why);
    exit(1);
}

static int q38_wex_open(const char *path) {
#ifdef _WIN32
    HANDLE h=CreateFileA(path,GENERIC_READ,FILE_SHARE_READ,NULL,OPEN_EXISTING,
                         FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED,NULL);
    if(h==INVALID_HANDLE_VALUE)return -1;
    int fd=_open_osfhandle((intptr_t)h,_O_RDONLY|_O_BINARY);
    if(fd<0)CloseHandle(h);
    return fd;
#elif defined(O_DIRECT)
    int fd=open(path,O_RDONLY|O_DIRECT);
    return fd>=0?fd:open(path,O_RDONLY);   /* a filesystem without O_DIRECT reads through the cache */
#elif defined(__APPLE__)
    return compat_open_direct(path);
#else
    return open(path,O_RDONLY);
#endif
}
static int64_t q38_wex_fsize(int fd) {
#ifdef _WIN32
    return (int64_t)compat_fsize(fd);
#else
    struct stat sb; return fstat(fd,&sb)?-1:(int64_t)sb.st_size;
#endif
}
/* One aligned read of exactly n bytes; 0 on success. */
static int q38_wex_read(int fd,void *buf,int64_t n,int64_t off) {
    return pread(fd,buf,(size_t)n,(off_t)off)==(ssize_t)n?0:-1;
}
#ifdef _WIN32
/* Per-thread FLS-cached manual-reset event pair for q38_wex_read2 (matching compat.h's
 * FLS pattern: released automatically on thread exit, avoiding CreateEventA/CloseHandle
 * per striped read even under OpenMP thread churn). */
typedef struct { HANDLE ev[2]; } Q38WexEvPair;
static VOID WINAPI q38_wex_ev_free(PVOID p) {
    Q38WexEvPair *ep=(Q38WexEvPair*)p;
    if(ep){
        if(ep->ev[0])CloseHandle(ep->ev[0]);
        if(ep->ev[1])CloseHandle(ep->ev[1]);
        free(ep);
    }
}
static int q38_wex_ev_pair(HANDLE ev[2],int *owned_out) {
    static volatile LONG fls_state=0;
    static DWORD fls_idx=FLS_OUT_OF_INDEXES;
    if(fls_state!=2){
        if(InterlockedCompareExchange(&fls_state,1,0)==0){
            fls_idx=FlsAlloc(q38_wex_ev_free);
            InterlockedExchange(&fls_state,2);
        } else {
            while(fls_state!=2)SwitchToThread();
        }
    }
    if(fls_idx!=FLS_OUT_OF_INDEXES){
        Q38WexEvPair *ep=(Q38WexEvPair*)FlsGetValue(fls_idx);
        if(!ep){
            ep=(Q38WexEvPair*)calloc(1,sizeof *ep);
            if(ep){
                ep->ev[0]=CreateEventA(NULL,TRUE,FALSE,NULL);
                ep->ev[1]=CreateEventA(NULL,TRUE,FALSE,NULL);
                if(!ep->ev[0]||!ep->ev[1]||!FlsSetValue(fls_idx,ep)){
                    if(ep->ev[0])CloseHandle(ep->ev[0]);
                    if(ep->ev[1])CloseHandle(ep->ev[1]);
                    free(ep); ep=NULL;
                }
            }
        }
        if(ep){
            ResetEvent(ep->ev[0]); ResetEvent(ep->ev[1]);
            ev[0]=ep->ev[0]; ev[1]=ep->ev[1];
            *owned_out=0;
            return 1;
        }
    }
    *owned_out=1;
    ev[0]=CreateEventA(NULL,TRUE,FALSE,NULL);
    ev[1]=CreateEventA(NULL,TRUE,FALSE,NULL);
    return ev[0]&&ev[1];
}
#endif
/* n bytes at off: the first cut from fd0, the rest from fd1 (a byte-identical mirror), both reads
 * in flight together. 0 on success, else the half that failed first (1: fd0's, 2: fd1's), with
 * errno = EIO and, on Windows, the read's GetLastError in compat_pread_lasterr. */
static int q38_wex_read2(int fd0,int fd1,uint8_t *buf,int64_t n,int64_t cut,int64_t off) {
#ifdef _WIN32
    int fd[2]={fd0,fd1},pending[2]={0,0},bad=0,owned_ev=0;
    int64_t at[2]={off,off+cut},len[2]={cut,n-cut};
    OVERLAPPED ov[2];HANDLE h[2],ev[2]={NULL,NULL};
    DWORD err=0;
#define Q38_READ2_FAIL(i,code) do{if(!bad){bad=(i)+1;err=(code);}}while(0)
    if(!q38_wex_ev_pair(ev,&owned_ev)){
        DWORD e=GetLastError();
        if(owned_ev){ if(ev[0])CloseHandle(ev[0]); if(ev[1])CloseHandle(ev[1]); }
        compat_pread_lasterr=e; errno=EIO;
        return 1;
    }
    for(int i=0;i<2;i++){
        intptr_t osfh=_get_osfhandle(fd[i]);
        if(osfh==-1||osfh==-2||len[i]>0x7FFFFFFF){Q38_READ2_FAIL(i,ERROR_INVALID_PARAMETER);continue;}
        h[i]=(HANDLE)osfh;
        memset(&ov[i],0,sizeof ov[i]);
        ov[i].Offset=(DWORD)((uint64_t)at[i]&0xFFFFFFFFu);ov[i].OffsetHigh=(DWORD)((uint64_t)at[i]>>32);
        ov[i].hEvent=ev[i];
        DWORD rd=0;
        if(ReadFile(h[i],buf+(i?cut:0),(DWORD)len[i],&rd,&ov[i])){if(rd!=(DWORD)len[i])Q38_READ2_FAIL(i,ERROR_HANDLE_EOF);}
        else if(GetLastError()==ERROR_IO_PENDING)pending[i]=1;
        else Q38_READ2_FAIL(i,GetLastError());
    }
    for(int i=0;i<2;i++){   /* every read in flight is waited for: buf must not be released under it */
        DWORD rd=0;
        if(pending[i]){
            if(!GetOverlappedResult(h[i],&ov[i],&rd,TRUE))Q38_READ2_FAIL(i,GetLastError());
            else if(rd!=(DWORD)len[i])Q38_READ2_FAIL(i,ERROR_HANDLE_EOF);
        }
        if(owned_ev&&ev[i])CloseHandle(ev[i]);
    }
#undef Q38_READ2_FAIL
    if(bad){compat_pread_lasterr=err;errno=EIO;}
    return bad;
#else
    /* shortcut: one read after the other (no overlap), upgrade with a second thread or io_uring if a Linux A/B wants it */
    if(q38_wex_read(fd0,buf,cut,off))return 1;
    return q38_wex_read(fd1,buf+cut,n-cut,off+cut)?2:0;
#endif
}
/* The stripe's cut for a record of n bytes whose hashed drive is r and second drive s: the two
 * drives' COLI_WEX_WEIGHTS shares, on a 4096-byte page; 0 when the record is one page. */
static int64_t q38_wex_stripe_cut(const int *wex_cut,int r,int s,int64_t n) {
    double wr=wex_cut[r]-(r?wex_cut[r-1]:0),ws=wex_cut[s]-(s?wex_cut[s-1]:0);
    int64_t pages=n/WEX_ALIGN;
    if(n%WEX_ALIGN||pages<2||!(wr+ws>0))return 0;
    int64_t first=(int64_t)((double)pages*wr/(wr+ws)+0.5);
    if(first<1)first=1;
    if(first>pages-1)first=pages-1;
    return first*WEX_ALIGN;
}

#include "wex4.h"
/* WEX4 container (wex4.h): the header page and the index are validated, COLI_WEX_ROOT pins the
 * root, and the caller gets what a WEX1 / WNR3 container gives it: the WexEntry table and a
 * header page with the legacy fields (for WNR3 also the WNMD descriptor of the model blob, whose
 * SHA-256 is checked here). The page keeps the root at byte 4064, so equal pages <=> same
 * container. Record bytes and offsets are those of the old container. */
static int q38_wex4_int4_entries(const Wex4View *v,const Cfg *c,const char *prefix,WexEntry *table,unsigned char *shas,uint32_t *model_blob_out,uint64_t *slab_out);
/* int4 = the tensor-name prefix of int4-g64 experts (q38_int4_attach_wex), NULL = MXFP4 expert records */
static int q38_wex4_manifest(int fd,const Cfg *c,unsigned char *page,unsigned char **table,
                             size_t *table_bytes,int64_t file_bytes,const char *int4) {
    Wex4Header h;Wex4View v;Wex4Record rec;Wex4Blob blob;
    void *index=NULL,*t=NULL,*model=NULL;
    uint64_t span,slab=0;uint32_t r,flags=0,model_blob=0;
    const char *pin=getenv("COLI_WEX_ROOT");
    int bad=1;
    /* int4 records have no EXPERT flag, so no expert grid in the header */
    if(wex4_parse_header(page,(uint64_t)file_bytes,&h)||
       (int4?h.layers!=0u:h.layers!=(uint32_t)c->layers||h.experts!=(uint32_t)c->experts))return -1;
    if(pin&&*pin){
        char hex[65];
        for(r=0;r<32u;r++)snprintf(hex+r*2u,3,"%02x",h.root[r]);
        if(strcasecmp(pin,hex)){fprintf(stderr,"[qwen38] WEX4 root %s is not the pinned COLI_WEX_ROOT\n",hex);return -1;}
    }
    uint32_t L=int4?(uint32_t)c->layers:h.layers,E=int4?(uint32_t)c->experts:h.experts;   /* the table's grid */
    span=wex4_align((uint64_t)L*E*sizeof(WexEntry));
    /* the record hashes sit right behind the table (span bytes), 32 per slot (COLI_WEX_VERIFY) */
    uint64_t shas=wex4_align((uint64_t)L*E*32u);
    if(posix_memalign(&index,WEX_ALIGN,(size_t)wex4_align(h.index_bytes)+WEX_ALIGN)||posix_memalign(&t,WEX_ALIGN,(size_t)(span+shas)))goto done;
    if(q38_wex_read(fd,index,(int64_t)wex4_align(h.index_bytes),(int64_t)h.index_offset))goto done;
    /* a pre-bit file (WEX4-SPEC 7.3.1: WNR4 expert records, required_features without bit 0x4) still loads */
    if(!int4)h.legacy=WEX4_LEGACY_WNR4_EXPERT;
    if(wex4_open(&h,(const unsigned char*)index,(size_t)wex4_align(h.index_bytes),&v))goto done;
    memset(t,0,(size_t)(span+shas));
    if(int4){
        if(q38_wex4_int4_entries(&v,c,int4,(WexEntry*)t,(unsigned char*)t+span,&model_blob,&slab))goto done;
        if(model_blob)flags|=WEX_HEADER_WNR4_I4;
    }
    for(r=0;!int4&&r<h.records;r++){
        wex4_get_record(&v,r,&rec);
        if(!(rec.flags&WEX4_REC_EXPERT))continue;
        size_t slot=(size_t)(rec.owner>>16)*h.experts+(rec.owner&0xffffu);
        memcpy((unsigned char*)t+span+slot*32u,rec.sha,32u);
        if(wex4_expert_entry(&v,r,&((WexEntry*)t)[slot]))goto done;
        if(wex4_align(rec.decoded)>slab)slab=wex4_align(rec.decoded);
        if(rec.flags&WEX4_REC_VALUE_EXACT)flags|=WEX_HEADER_CANONICAL_ZERO;
        if(rec.codec==WEX4_CODEC_WNR3){
            if(flags&WEX_HEADER_WNR4)goto done;
            flags|=WEX_HEADER_NEURAL_RANS3;
            if(model_blob&&model_blob!=rec.blob)goto done;   /* one registered model */
            model_blob=rec.blob;
        } else if(rec.codec==WEX4_CODEC_WNR4){
            if(flags&WEX_HEADER_NEURAL_RANS3)goto done;
            flags|=WEX_HEADER_WNR4;
            if(model_blob&&model_blob!=rec.blob)goto done;   /* one registered model */
            model_blob=rec.blob;
        }
    }
    for(r=0;(flags&WEX_HEADER_CANONICAL_ZERO)&&r<h.records;r++){   /* canonical zero is per container here */
        wex4_get_record(&v,r,&rec);
        if((rec.codec==WEX4_CODEC_WNR3||rec.codec==WEX4_CODEC_WNR4)&&!(rec.flags&WEX4_REC_VALUE_EXACT))goto done;
    }
    /* canonical zero comes from the hashed index alone: a pre-bit file cannot say it there, so one whose records are
     * in that form is refused record by record (wex_nr3_owner_ok) until it is re-stamped */
    if((flags&WEX_HEADER_WNR4)&&!(h.required&WEX4_REQ_WNR4_EXPERT))
        fprintf(stderr,"[qwen38] pre-bit WNR4 container (required_features without bit 0x4): read in legacy mode. "
                       "Re-stamp it with tools/wex4_restamp.py; its root changes, so a COLI_WEX_ROOT pin must follow\n");
    memset(&blob,0,sizeof blob);
    if(model_blob){
        unsigned char digest[32];uint64_t at;
        wex4_get_blob(&v,model_blob-1u,&blob);
        if(int4&&(blob.kind!=WEX4_BLOB_WNM4||blob.bytes!=196688u||!blob.id))goto done;
        if(!int4&&(flags&WEX_HEADER_WNR4)&&(blob.kind!=WEX4_BLOB_WNM4||!blob.bytes||blob.bytes>WEX4_MAX_DECODED||!blob.id))goto done;
        if(posix_memalign(&model,WEX_ALIGN,(size_t)wex4_align(blob.bytes))||
           q38_wex_read(fd,model,(int64_t)wex4_align(blob.bytes),(int64_t)blob.offset))goto done;
        wex4_sha256((const unsigned char*)model,(size_t)blob.bytes,digest);
        if(memcmp(digest,blob.sha,32u))goto done;
        for(at=blob.bytes;at<wex4_align(blob.bytes);at++)if(((const unsigned char*)model)[at])goto done;
    }
    {
        WexHeader legacy={model_blob?WEX_MAGIC_V3:WEX_MAGIC_V1,model_blob?3u:1u,L,E,slab,
                          model_blob?blob.offset+wex4_align(blob.bytes):WEX_ALIGN,flags,0u};
        memset(page,0,WEX_ALIGN);
        memcpy(page,&legacy,sizeof legacy);
        if(model_blob){   /* where q38_wex_model looks for the model */
            uint32_t words[6]={WEX_NR2_DESCRIPTOR_MAGIC,(uint32_t)blob.bytes,(uint32_t)blob.offset,(uint32_t)(blob.offset>>32),blob.id,0u};
            memcpy(page+WEX_NR2_DESCRIPTOR_OFFSET,words,sizeof words);
        }
        uint32_t marker=WEX4_MAGIC;
        memcpy(page+56u,&marker,4u);   /* tells the caller the hashes are behind the table */
        memcpy(page+WEX4_HEADER_HASHED,h.root,32u);
    }
    fprintf(stderr,"[qwen38] WEX4 container (hashed header and index)\n");
    *table=(unsigned char*)t;*table_bytes=(size_t)L*E*sizeof(WexEntry);t=NULL;bad=0;
done:
    if(index)compat_aligned_free(index);
    if(model)compat_aligned_free(model);
    if(t)compat_aligned_free(t);
    return bad?-1:0;
}

/* int4-g64 experts in a WEX4 container (wex4_convert.py pack --experts int4): one RAW record per
 * expert holding exactly the sidecar's six tensors, by name, in its record order (gate, up, down
 * codes, then their f32 scales; qwen38_core.h's int4 sidecar). Each present expert's entry gets
 * the record's place and size (codec 0, flags 0) and its SHA-256; an expert with no gate codes
 * stays absent (total_bytes 0, the attach refuses it inside the loaded range). -1 on anything
 * else: a part missing, another dtype, shape, order, codec or record. */
static int q38_wex4_parse_u32(const unsigned char *s,const unsigned char *end,int limit,int *val_out,const unsigned char **next_out) {
    if(s>=end||*s<'0'||*s>'9')return -1;
    if(*s=='0'&&s+1<end&&s[1]>='0'&&s[1]<='9')return -1;   /* canonical decimal only */
    int64_t v=0;
    while(s<end&&*s>='0'&&*s<='9'){
        v=v*10+(*s-'0');
        if(v>=limit)return -1;
        s++;
    }
    *val_out=(int)v; *next_out=s;
    return 0;
}
static int q38_wex4_int4_entries(const Wex4View *v,const Cfg *c,const char *prefix,WexEntry *table,unsigned char *shas,uint32_t *model_blob_out,uint64_t *slab_out) {
    static const char *proj[3]={"gate_proj","up_proj","down_proj"};
    int64_t rows[3]={c->inter,c->inter,c->hidden},cols[3]={c->hidden,c->hidden,c->inter},record=0;
    uint32_t model_blob=0;
    /* the sidecar's index.json (pack --extra) names the code layout: same-shape codes of another encoding
     * would pass the checks below, so its format and layout strings must be in the metadata
     * shortcut: substring match in the meta JSON, not a parse; enough while one int4 format exists */
    static const char *need[3]={Q38_INT4_FORMAT,"planar64-v8","f32-per-64"};
    for(int k=0;k<3;k++){
        size_t n=strlen(need[k]),i=0;
        while(i+n<=v->h.meta_bytes&&memcmp(v->meta+i,need[k],n))i++;
        if(i+n>v->h.meta_bytes){fprintf(stderr,"[qwen38] WEX4 int4 container: no %s in its metadata "
                                                "(pack it with --extra experts-int4g64/index.json)\n",need[k]);return -1;}
    }
    for(int k=0;k<3;k++)record+=rows[k]*(q38_int4_row_bytes((int)cols[k])+q38_int4_groups((int)cols[k])*(int64_t)sizeof(float));
    uint64_t aligned=wex4_align((uint64_t)record);
    if(slab_out)*slab_out=aligned;
    /* Single linear pass over the index records (replaces L*E*6 binary searches). */
    const size_t plen=strlen(prefix);
    static const char mid_l[]=".layers.", mid_e[]=".mlp.experts.", tail_g[]=".gate_proj.weight";
    const size_t mid_l_len=sizeof(mid_l)-1, mid_e_len=sizeof(mid_e)-1, tail_g_len=sizeof(tail_g)-1;
    for(uint32_t r=0;r<v->h.records;r++){
        Wex4Record rec; Wex4Tensor t;
        wex4_get_record(v,r,&rec);
        if(!rec.tensor_count)continue;
        wex4_get_tensor(v,rec.first_tensor,&t);
        const unsigned char *p=t.name,*end=t.name+t.name_len;
        if((size_t)(end-p)<=plen+mid_l_len||memcmp(p,prefix,plen)||memcmp(p+plen,mid_l,mid_l_len))continue;
        p+=plen+mid_l_len;
        int layer=0,expert=0;
        if(q38_wex4_parse_u32(p,end,c->layers,&layer,&p))continue;
        if((size_t)(end-p)<=mid_e_len||memcmp(p,mid_e,mid_e_len))continue;
        p+=mid_e_len;
        if(q38_wex4_parse_u32(p,end,c->experts,&expert,&p))continue;
        if((size_t)(end-p)!=tail_g_len||memcmp(p,tail_g,tail_g_len))continue;
        if((rec.codec!=WEX4_CODEC_RAW&&rec.codec!=WEX4_CODEC_WNR4)||rec.flags||rec.tensor_count!=6u||
           rec.decoded!=(uint64_t)record||rec.first_tensor+6u>v->h.tensors)return -1;
        uint64_t at=0;
        for(int part=0;part<6;part++){
            int k=part%3,scale=part>=3; char name[384];
            int n=snprintf(name,sizeof name,"%s.layers.%d.mlp.experts.%d.%s.weight%s",prefix,layer,expert,proj[k],scale?".qs":"");
            if(n<=0||(size_t)n>=sizeof name)return -1;
            wex4_get_tensor(v,rec.first_tensor+(uint32_t)part,&t);
            int64_t width=scale?q38_int4_groups((int)cols[k]):q38_int4_row_bytes((int)cols[k]);
            if(t.name_len!=(uint32_t)n||memcmp(t.name,name,(size_t)n)||
               t.dtype!=(scale?13u:WEX4_DT_U8)||t.rank!=2||t.shape[0]!=(uint64_t)rows[k]||t.shape[1]!=(uint64_t)width||
               t.record_count!=1||t.record!=r||t.offset!=at)return -1;
            at+=t.nbytes;
        }
        if(at!=(uint64_t)record)return -1;
        if(rec.codec==WEX4_CODEC_WNR4){
            if(!rec.blob||(model_blob&&model_blob!=rec.blob))return -1;
            model_blob=rec.blob;
        }
        size_t slot=(size_t)layer*c->experts+expert;
        if(table[slot].total_bytes)return -1;   /* duplicate expert record */
        memset(&table[slot],0,sizeof table[slot]);
        table[slot].file_offset=rec.offset;
        table[slot].total_bytes=rec.stored;
        table[slot].weight_bytes=(uint32_t)rec.decoded;
        table[slot].scale_bytes=(uint32_t)aligned;
        table[slot].scale_offsets[0]=rec.owner;
        table[slot].flags=(rec.codec==WEX4_CODEC_WNR4)?WEX_ENTRY_WNR4_I4:0u;
        memcpy(shas+slot*32u,rec.sha,32u);
    }
    if(model_blob_out)*model_blob_out=model_blob;
    return 0;
}

/* The header page and the table of one container (aligned buffers, the caller frees
 * both with compat_aligned_free); 0 when they are this model's WEX1. *wex4 (when not NULL)
 * is 1 for a WEX4 file, whose page comes back rewritten in the WEX1/WNR3 shape. */
static int q38_wex_manifest(int fd,const Cfg *c,unsigned char **page,unsigned char **table,
                            size_t *table_bytes,int64_t *file_bytes,int *wex4,const char *int4) {
    size_t bytes=0,span=0;void *p=NULL,*t=NULL;
    *page=*table=NULL;*file_bytes=q38_wex_fsize(fd);
    if(wex4)*wex4=0;
    if(*file_bytes<WEX_ALIGN||posix_memalign(&p,WEX_ALIGN,WEX_ALIGN))return -1;
    *page=(unsigned char*)p;
    if(q38_wex_read(fd,p,WEX_ALIGN,0))return -1;
    if(wex_read_u32_le((const unsigned char*)p)==WEX4_MAGIC){
        if(wex4)*wex4=1;
        return q38_wex4_manifest(fd,c,(unsigned char*)p,table,table_bytes,*file_bytes,int4);
    }
    if(int4)return -1;   /* int4-g64 records are read from WEX4 containers only */
    if(q38_mx4_env("COLI_WEX_ROOT")){   /* a pinned root refuses a legacy file: it has no root (W06) */
        fprintf(stderr,"[qwen38] a container that is not WEX4 is not the pinned COLI_WEX_ROOT\n");
        return -1;
    }
    const WexHeader *h=(const WexHeader*)p;
    int wex1=h->magic==WEX_MAGIC_V1&&h->version==1u;
    int wnr3=h->magic==WEX_MAGIC_V3&&h->version==3u&&(h->flags&WEX_HEADER_NEURAL_RANS3);
    if(!(wex1||wnr3)||wex_validate_header(h,(uint64_t)*file_bytes,c->layers,c->experts,&bytes,&span))return -1;
    if(posix_memalign(&t,WEX_ALIGN,span))return -1;
    *table=(unsigned char*)t;*table_bytes=bytes;
    /* trust boundary: every entry's offsets, sizes and codec against the header and the file */
    return q38_wex_read(fd,t,(int64_t)span,(int64_t)h->table_offset)||
           wex_validate_table(h,(const WexEntry*)t,(uint64_t)*file_bytes)?-1:0;
}

/* WNR3: the container's WNM2 model, registered with the CPU decoder and the helper. */
static void q38_wex_model(int fd,const unsigned char *page,const char *path) {
    uint64_t at=0,aligned=0;uint32_t bytes=0,id=0,got=0;void *blob=NULL;
    int bad=wex_nr2_model_location((const WexHeader*)page,page,&at,&bytes,&id)||wex_aligned_size(bytes,&aligned)||
            posix_memalign(&blob,WEX_ALIGN,(size_t)aligned)||q38_wex_read(fd,blob,(int64_t)aligned,(int64_t)at)||
            coli_wex_register_model((const unsigned char*)blob,bytes,&got)||got!=id;
    if(blob)compat_aligned_free(blob);
    if(bad)q38_mx4_refuse(path,"its WNM2 model does not load");
}

/* WNR4-I4: the container's WNM4 kind-3 model blob (196,688 B), registered with CPU & CUDA helper. */
static void q38_wex_i4_model(int fd,const unsigned char *page,const char *path) {
    const unsigned char *d=page+WEX_NR2_DESCRIPTOR_OFFSET;
    uint32_t magic=wex_read_u32_le(d),bytes=wex_read_u32_le(d+4u),id=wex_read_u32_le(d+16u),got=0;
    uint64_t at=(uint64_t)wex_read_u32_le(d+8u)|(uint64_t)wex_read_u32_le(d+12u)<<32,aligned=0;
    void *blob=NULL;
    int bad=magic!=WEX_NR2_DESCRIPTOR_MAGIC||bytes!=196688u||!id||wex_read_u32_le(d+20u)||
            at<WEX_ALIGN||(at&(WEX_ALIGN-1u))||wex_aligned_size(bytes,&aligned)||
            posix_memalign(&blob,WEX_ALIGN,(size_t)aligned)||q38_wex_read(fd,blob,(int64_t)aligned,(int64_t)at)||
            coli_wex_register_wnr4_i4_model((const unsigned char*)blob,bytes,&got)||got!=id;
    if(blob)compat_aligned_free(blob);
    if(bad)q38_mx4_refuse(path,"its WNM4-I4 model does not load");
}

/* WNR4-MX: the container's WNM4 model blob, registered with CPU & CUDA helper. */
static void q38_wex_wnr4_model(int fd,const unsigned char *page,const char *path) {
    const unsigned char *d=page+WEX_NR2_DESCRIPTOR_OFFSET;
    uint32_t magic=wex_read_u32_le(d),bytes=wex_read_u32_le(d+4u),id=wex_read_u32_le(d+16u),got=0;
    uint64_t at=(uint64_t)wex_read_u32_le(d+8u)|(uint64_t)wex_read_u32_le(d+12u)<<32,aligned=0;
    void *blob=NULL;
    int bad=magic!=WEX_NR2_DESCRIPTOR_MAGIC||!bytes||bytes>WEX4_MAX_DECODED||!id||wex_read_u32_le(d+20u)||
            at<WEX_ALIGN||(at&(WEX_ALIGN-1u))||wex_aligned_size(bytes,&aligned)||
            posix_memalign(&blob,WEX_ALIGN,(size_t)aligned)||q38_wex_read(fd,blob,(int64_t)aligned,(int64_t)at)||
            coli_wex_register_wnr4_model((const unsigned char*)blob,bytes,&got)||got!=id;
    if(blob)compat_aligned_free(blob);
    if(bad)q38_mx4_refuse(path,"its WNM4 model does not load");
}

/* One entry is this model's MXFP4 record: raw (codec 0), codec 5 (WNR3) or codec 8 (WNR4)
 * (wex_validate_table / wex4_open has checked its place in the file and its size against its codec). */
static int q38_wex_entry_ok(const WexEntry *e,const Cfg *c,const int64_t scale_off[3],
                            const int64_t weight_off[3],int64_t raw,int64_t record,int nr3,int nr4) {
    uint64_t r=0,a=0;
    int raw_ok=!e->flags&&e->total_bytes==(uint32_t)record;
    int nr3_ok=nr3&&e->flags==WEX_ENTRY_NEURAL_RANS3&&e->total_bytes<(uint32_t)record;
    int nr4_ok=nr4&&e->flags==WEX_ENTRY_WNR4&&e->total_bytes<(uint32_t)record;
    if(!(raw_ok||nr3_ok||nr4_ok)||wex_entry_raw_sizes(e,&r,&a)||(int64_t)r!=raw||(int64_t)a!=record)return 0;
    static const int slot_of[3]={0,2,1};
    for(int w=0;w<3;w++){
        int k=slot_of[w];
        if(e->weight_shapes[w][0]!=q38_mx4_rows(c,k)||e->weight_shapes[w][1]*2!=q38_mx4_cols(c,k)||
           e->scale_offsets[w]!=(uint32_t)scale_off[w]||e->weight_offsets[w]!=(uint32_t)weight_off[w])return 0;
    }
    return 1;
}

static void q38_mx4_attach_wex(Model *m,Q38Int4Experts *x,const char *path) {
    Cfg *c=&m->c;
    int fd=q38_wex_open(path);
    if(fd<0)q38_mx4_refuse(path,"cannot be opened");
    unsigned char *page,*table;size_t table_bytes;int64_t file_bytes;
    if(q38_wex_manifest(fd,c,&page,&table,&table_bytes,&file_bytes,&x->wex4,x->mx?NULL:m->prefix))
        q38_mx4_refuse(path,x->mx?"is not a WEX1, WNR3 or WNR4 container of this model's layers and experts "
                                  "(WEX2, palette and WNR/WNR2 records are not read here)":
                                  "is not a WEX4 container of this model's int4-g64 experts (Q38_EXPERT_INT4=1: "
                                  "one RAW or WNR4-I4 record of the sidecar's six tensors per expert, wex4_convert.py --experts int4)");
    const WexHeader *h=(const WexHeader*)page;
    x->wex_flags=h->flags;x->nr3=!!(h->flags&WEX_HEADER_NEURAL_RANS3);x->nr4=!!(h->flags&WEX_HEADER_WNR4);x->nr4_i4=!!(h->flags&WEX_HEADER_WNR4_I4);
    if(x->nr3){
        q38_wex_model(fd,page,path);
        if(coli_wex_container_refused(h->flags,"qwen38"))q38_mx4_refuse(path,"canonical-zero container refused");
        if(!coli_wex_cuda_nr3_available())
            fprintf(stderr,"[qwen38] WNR3 container without kaira_wex_cuda.dll (helper feature 16) next to the "
                           "engine: every miss decodes on the CPU (~33 MB/s, a test path)\n");
    }
    if(x->nr4){
        q38_wex_wnr4_model(fd,page,path);
        if(coli_wex_container_refused(h->flags,"qwen38"))q38_mx4_refuse(path,"canonical-zero container refused");
        if(!coli_wex_cuda_nr4_available())
            fprintf(stderr,"[qwen38] WNR4 container without kaira_wex_cuda.dll (helper feature 64) next to the "
                           "engine: every miss decodes on the CPU (a test path)\n");
    }
    if(x->nr4_i4){
        q38_wex_i4_model(fd,page,path);
        if(!coli_wex_cuda_nr4_i4_available())
            fprintf(stderr,"[qwen38] WNR4-I4 container without kaira_wex_cuda.dll (helper feature 128) next to the "
                           "engine: every miss decodes on the CPU\n");
    }
    const WexEntry *entries=(const WexEntry*)table;
    for(int layer=m->range_begin;layer<m->range_end;layer++)
        for(int expert=0;expert<c->experts;expert++)
            if(x->mx?!q38_wex_entry_ok(&entries[(int64_t)layer*c->experts+expert],c,x->mx_scale_off,x->mx_weight_off,
                                       x->mx_raw,x->record_bytes,x->nr3,x->nr4):
                     !entries[(int64_t)layer*c->experts+expert].total_bytes){   /* int4: the manifest checked the rest */
                char why[200];
                snprintf(why,sizeof why,"layer %d expert %d is missing or is not one %s record of %lld bytes%s",
                         layer,expert,x->mx?"MXFP4":"int4-g64",(long long)(x->mx?x->mx_raw:x->record_bytes),
                         x->mx?" (codec 0, codec 5 in WNR3, or codec 8 in WNR4)":"");
                q38_mx4_refuse(path,why);
            }
    x->wex_fd[0]=fd;x->wex_n=1;
    {   /* COLI_WEX_VERIFY=1: each record's stored bytes are hashed at their first read (per layout) */
        uint32_t marker;const char *verify=q38_mx4_env("COLI_WEX_VERIFY");
        memcpy(&marker,page+56u,4u);
        if(verify&&atoi(verify)){
            if(marker==WEX4_MAGIC){
                x->wex_seen=(unsigned char*)calloc((size_t)c->layers*c->experts,1u);
                if(!x->wex_seen){fprintf(stderr,"OOM WEX4 first-read marks\n");exit(1);}
                x->wex_sha=table+wex4_align(table_bytes);
            }
            fprintf(stderr,"[qwen38] WEX4 first-read SHA-256 of every record: %s\n",
                    x->wex_sha?"on (COLI_WEX_VERIFY=1)":"off (not a WEX4 container: no record hashes)");
        }
    }
    /* mirrors: the same file name in each dir, header page and table byte-identical */
    const char *list=q38_mx4_env("COLI_WEX_EXTRA_MIRRORS");
    const char *base=path+strlen(path);
    while(base>path&&base[-1]!='/'&&base[-1]!='\\')base--;
    char dirs[4096];snprintf(dirs,sizeof dirs,"%s",list?list:"");
    for(char *dir=dirs,*next;dir&&*dir&&x->wex_n<4;dir=next){
        char *sep=dir;while(*sep&&*sep!=';'&&*sep!=',')sep++;
        next=*sep?sep+1:NULL;*sep=0;
        while(*dir==' ')dir++;
        if(!*dir)continue;
        char mirror[8192];snprintf(mirror,sizeof mirror,"%s/%s",dir,base);
        int mfd=q38_wex_open(mirror);
        if(mfd<0){fprintf(stderr,"[qwen38] WEX mirror %s cannot be opened; ignored\n",mirror);continue;}
        unsigned char *mpage,*mtable;size_t mbytes;int64_t msize;
        int same=!q38_wex_manifest(mfd,c,&mpage,&mtable,&mbytes,&msize,NULL,x->mx?NULL:m->prefix)&&msize==file_bytes&&
                 mbytes==table_bytes&&!memcmp(mpage,page,WEX_ALIGN)&&!memcmp(mtable,table,table_bytes);
        compat_aligned_free(mpage);compat_aligned_free(mtable);
        if(!same){fprintf(stderr,"[qwen38] WEX mirror %s differs from %s; ignored\n",mirror,path);close(mfd);continue;}
        x->wex_fd[x->wex_n++]=mfd;
        fprintf(stderr,"[qwen38] WEX mirror active: %s\n",mirror);
    }
    compat_aligned_free(page);
    x->wex_entry=(WexEntry*)table;   /* kept: the reads and the decoder need each entry */
    /* the read split: drive r takes the hash bytes below cut[r] */
    double w[4]={1,1,1,1},sum=0;int custom=0;
    const char *weights=q38_mx4_env("COLI_WEX_WEIGHTS");
    if(weights){
        char b[128];snprintf(b,sizeof b,"%s",weights);int k=0,bad=0;
        for(char *t=strtok(b,", ");t;t=strtok(NULL,", ")){
            double v=atof(t);
            if(!(v>0)||k>=4){bad=1;break;}
            w[k++]=v;
        }
        custom=!bad&&k==x->wex_n;
        if(!custom)fprintf(stderr,"[qwen38] COLI_WEX_WEIGHTS '%s' ignored (want %d positive weights)\n",
                           weights,x->wex_n);
    }
    if(!custom)for(int r=0;r<4;r++)w[r]=1;
    for(int r=0;r<x->wex_n;r++)sum+=w[r];
    double acc=0;
    for(int r=0;r<x->wex_n;r++){ acc+=w[r]; x->wex_cut[r]=(int)(acc/sum*256.0+0.5); }
    x->wex_cut[x->wex_n-1]=256;
    const char *stripe=q38_mx4_env("COLI_WEX_STRIPE");
    x->wex_stripe=x->wex_n>1&&stripe&&stripe[0]=='1';
    fprintf(stderr,"[qwen38] %s experts from %s %s: %lld-byte records, direct reads, %d drive(s)",x->mx?"MXFP4":"int4-g64",
            x->wex4?(x->nr4?"WEX4 (WNR4 records)":x->nr3?"WEX4 (WNR3 records)":x->nr4_i4?"WEX4 (WNR4-I4 records)":"WEX4"):x->nr3?"WNR3":"WEX1",path,(long long)x->record_bytes,x->wex_n);
    for(int r=0;r<x->wex_n&&x->wex_n>1;r++)fprintf(stderr,"%s%.0f%%",r?" ":" split ",100.0*w[r]/sum);
    if(x->wex_stripe)fprintf(stderr,", a lone miss striped over two drives (COLI_WEX_STRIPE=1)");
    fprintf(stderr,"\n");
}

/* Quark tensor `name` of one matrix; NULL unless dtype and shape are this model's. */
static st_tensor *q38_mx4_quark_tensor(Model *m,Q38Int4Experts *x,int layer,int expert,int k,int scale) {
    static const char *proj[3]={"gate_proj","up_proj","down_proj"};
    char suffix[192],name[320];
    snprintf(suffix,sizeof suffix,"mlp.experts.%d.%s.weight%s",expert,proj[k],scale?"_scale":"");
    q38_name(m,name,sizeof name,layer,suffix);
    st_tensor *t=st_find(&x->S,name);
    int64_t rows=q38_mx4_rows(&m->c,k),cols=q38_mx4_cols(&m->c,k);
    int64_t width=scale?(cols+31)/32:(cols+1)/2;
    /* trust boundary: U8 nibbles, U8 or F8_E8M0 scales, exactly this geometry */
    if(!t||(t->dtype!=3&&!(scale&&t->dtype==5))||t->rank!=2||t->shape[0]!=rows||t->shape[1]!=width||
       t->nbytes!=rows*width)return NULL;
    return t;
}

static void q38_mx4_attach_quark(Model *m,Q38Int4Experts *x,const char *dir) {
    st_init(&x->S,dir);
    for(int layer=m->range_begin;layer<m->range_end;layer++)
        for(int expert=0;expert<m->c.experts;expert++)
            for(int part=0;part<6;part++)
                if(!q38_mx4_quark_tensor(m,x,layer,expert,part%3,part>=3)){
                    char why[200];
                    snprintf(why,sizeof why,"layer %d expert %d has no U8 Quark MXFP4 %s of this geometry "
                             "(gate/up/down_proj.weight + weight_scale)",layer,expert,part>=3?"scale":"weight");
                    q38_mx4_refuse(dir,why);
                }
    fprintf(stderr,"[qwen38] MXFP4 experts from the Quark shards in %s: %lld-byte records "
                   "(no container: six reads per expert)\n",dir,(long long)x->record_bytes);
}

/* COLI_WEX_PATH or Q38_MXFP4_DIR: the routed experts of the model's layers as MXFP4 records.
 * COLI_WEX_PATH with Q38_EXPERT_INT4=1: the int4-g64 sidecar's records from a WEX4 container
 * instead (wex4_convert.py pack --experts int4), read like the MXFP4 ones (direct reads, mirrors,
 * COLI_WEX_ROOT, COLI_WEX_VERIFY) and computed like the sidecar's; the sidecar folder is not read. */
static void q38_expert_mx4_attach(Model *m) {
    const char *path=q38_mx4_env("COLI_WEX_PATH"),*dir=q38_mx4_env("Q38_MXFP4_DIR");
    if(!path&&!dir)return;
    if(path&&dir)q38_mx4_refuse(path,"COLI_WEX_PATH and Q38_MXFP4_DIR are both set; pick one");
    Q38Int4Experts *x=(Q38Int4Experts*)calloc(1,sizeof(*x));
    if(!x){fprintf(stderr,"OOM MXFP4 expert index\n");exit(1);}
    if(path&&q38_expert_int4_wanted()==1){
        Cfg *c=&m->c;int rows[3]={c->inter,c->inter,c->hidden},cols[3]={c->hidden,c->hidden,c->inter};
        for(int k=0;k<3;k++){   /* the sidecar's record geometry (q38_expert_int4_attach) */
            x->code_bytes[k]=(int64_t)rows[k]*q38_int4_row_bytes(cols[k]);
            x->scale_count[k]=(int64_t)rows[k]*q38_int4_groups(cols[k]);
            x->scale_off+=x->code_bytes[k];
        }
        x->record_bytes=x->scale_off+(x->scale_count[0]+x->scale_count[1]+x->scale_count[2])*(int64_t)sizeof(float);
        if(x->record_bytes>UINT32_MAX/2)q38_mx4_refuse(path,"an expert of this geometry exceeds a WEX record");
        q38_mx4_attach_wex(m,x,path);
        m->x4=x;
        return;
    }
    x->mx=1;
    x->record_bytes=q38_mx4_layout(&m->c,x->mx_scale_off,x->mx_weight_off,&x->mx_raw);
    if(x->record_bytes>UINT32_MAX)q38_mx4_refuse(path?path:dir,"an expert of this geometry exceeds a WEX record");
    if(path)q38_mx4_attach_wex(m,x,path); else q38_mx4_attach_quark(m,x,dir);
    const char *direct=q38_mx4_env("COLI_WEX_GPU_DIRECT");
    if(path&&direct&&strcmp(direct,"0"))
        fprintf(stderr,"[qwen38] COLI_WEX_GPU_DIRECT=%s: qwen38 has no direct-to-VRAM fill yet; records decode "
                       "into RAM slots and the CUDA tier copies them from there\n",direct);
    m->x4=x;
}

/* Point a slot's three matrices into one record. */
static void q38_mx4_bind(Model *m,Slot *slot,uint8_t *record) {
    const Q38Int4Experts *x=m->x4;
    Q38Weight *dst[3]={&slot->gate,&slot->up,&slot->down};
    for(int k=0;k<3;k++){
        Q38Weight *weight=dst[k];int w=q38_mx4_matrix[k];q38_weight_free(weight);
        weight->rows=(int)q38_mx4_rows(&m->c,k);weight->cols=(int)q38_mx4_cols(&m->c,k);
        weight->data=record+x->mx_weight_off[w];weight->e8=record+x->mx_scale_off[w];
        weight->elements=(int64_t)weight->rows*weight->cols;
        weight->scale_count=(int64_t)weight->rows*((weight->cols+31)/32);
        weight->kind=Q38_WEIGHT_MXFP4;
    }
}

/* The slot's 4096-aligned record inside its slab (an over-allocation, so the plain free()
 * of every slot teardown stays right). */
static uint8_t *q38_mx4_record(const Slot *slot) {
    return (uint8_t*)(((uintptr_t)slot->int4_slab+WEX_ALIGN-1)&~(uintptr_t)(WEX_ALIGN-1));
}
static const WexEntry *q38_mx4_entry(const Model *m,int layer,int expert) {
    return &m->x4->wex_entry[(int64_t)layer*m->c.experts+expert];
}
/* Non-zero while q38cc_dm_serve is serving a CUDA-chain hybrid layer whose GPU stream
 * is spinning in cc_wait_host: WEX demand misses must decode on the CPU without invoking
 * kaira_wex_cuda.dll on Device 0 (which would deadlock the spinning stream under WDDM). */
static int g_q38_dm_cpu_decode;

/* A WNR3, WNR4 or WNR4-I4 record read into its slab's tail becomes the raw slab in place (helper or CPU). */
static void q38_mx4_decode(Model *m,int layer,int expert,uint8_t *record) {
    const WexEntry *e=q38_mx4_entry(m,layer,expert);
    const int cpu_only=__atomic_load_n(&g_q38_dm_cpu_decode,__ATOMIC_ACQUIRE)>0;
    if(e->flags==WEX_ENTRY_WNR4_I4){
        const Cfg *c=&m->c;
        const uint32_t rows[3]={(uint32_t)c->inter,(uint32_t)c->inter,(uint32_t)c->hidden};
        const uint32_t cols[3]={(uint32_t)c->hidden,(uint32_t)c->hidden,(uint32_t)c->inter};
        size_t tail=wex_record_read_offset(e);
        const unsigned char *rec_ptr=record+tail;
        size_t tot=e->total_bytes;
        uint32_t owner=e->scale_offsets[0];
        unsigned char *dst_ptr=record;
        int st=-1;
        if(cpu_only){
#ifndef COLI_SEGMENT_ADAPTER
            Wnr4I4Geo geo;
            const Wnr4I4Model *im=(tot>=WNR4_HEADER_BYTES)?wex_wnr4_i4_find(wex_read_u32_le(rec_ptr+4u),NULL):NULL;
            if(im&&!wnr4_i4_geo(&geo,3u,rows,cols,0u)&&geo.raw<=wex4_align((uint64_t)m->x4->record_bytes)){
                static __thread unsigned char *i4_tmp; static __thread size_t i4_cap;
                if(i4_cap<(size_t)geo.raw){
                    unsigned char *nb=(unsigned char*)realloc(i4_tmp,(size_t)geo.raw);
                    if(nb){ i4_tmp=nb; i4_cap=(size_t)geo.raw; }
                }
                if(i4_cap>=(size_t)geo.raw){
                    int nth = 4;
#ifdef _OPENMP
                    if(omp_in_parallel()) nth = 1;
                    else { int mt = omp_get_max_threads(); nth = mt > 16 ? 16 : (mt < 4 ? 4 : mt); }
#endif
                    uint32_t err=wnr4_i4_decode(im,&geo,rec_ptr,tot,owner,i4_tmp,nth);
                    if(!err){ memcpy(dst_ptr,i4_tmp,(size_t)geo.raw); st=0; }
                }
            }
#else
            coli_wex_decode_wnr4_i4_batch_to_host(1,3u,rows,cols,0u,&rec_ptr,&tot,&owner,-1,&dst_ptr,&st);
#endif
        } else {
            st=coli_wex_decode_wnr4_i4_record(3u,rows,cols,0u,rec_ptr,tot,owner,dst_ptr,
                                              (size_t)wex4_align((uint64_t)m->x4->record_bytes));
        }
        if(st){
            fprintf(stderr,"[qwen38] WNR4-I4 record of layer %d expert %d does not decode (corrupt container)\n",layer,expert);
            exit(1);
        }
        return;
    }
#ifndef COLI_SEGMENT_ADAPTER
    if(cpu_only){
        size_t cap=(size_t)m->x4->record_bytes;
        size_t at=wex_record_read_offset(e);
        int err=-1;
        if(wex_entry_is_wnr4(e)){
            const Wnr4Model *wm=(at&&at<=cap&&e->total_bytes>=WNR4_HEADER_BYTES&&e->total_bytes<=cap-at)
                                ? wex_wnr4_find(wex_read_u32_le(record+at+4u),NULL) : NULL;
            Wnr4Geo geo; uint64_t raw=0, aligned_raw=0;
            if(wm&&!wex_entry_raw_sizes(e,&raw,&aligned_raw)&&aligned_raw<=cap&&!wex_wnr4_geo_kind(e,wm->kind,&geo)){
                /* Copy the smaller compressed record (~1.6 MB) into scratch so wnr4_decode writes
                 * directly into `record` (~3.5-5 MB) with zero post-decode memcpy. */
                static __thread unsigned char *comp_tmp; static __thread size_t comp_cap;
                const size_t cbytes = (size_t)e->total_bytes;
                if(comp_cap < cbytes){
                    unsigned char *nb=(unsigned char*)realloc(comp_tmp, cbytes);
                    if(nb){ comp_tmp=nb; comp_cap=cbytes; }
                }
                if(comp_cap >= cbytes){
                    memcpy(comp_tmp, record+at, cbytes);
                    int nth = 4;
#ifdef _OPENMP
                    if(omp_in_parallel()) nth = 1;
                    else { int mt = omp_get_max_threads(); nth = mt > 16 ? 16 : (mt < 4 ? 4 : mt); }
#endif
                    uint32_t r=wnr4_decode(wm,&geo,comp_tmp,cbytes,wex_read_u32_le(comp_tmp+8u),record,nth);
                    if(!r) err=0;
                }
            }
        } else if(wex_entry_nr_model(e)){
            const WexNr2Model *nm=(at&&at<=cap&&e->total_bytes>=WEX_NR2_HEADER_BYTES&&e->total_bytes<=cap-at)
                                  ? wex_nr2_find(wex_read_u32_le(record+at+4u),NULL) : NULL;
            if(nm){
                if(e->flags==WEX_ENTRY_NEURAL_RANS3){
                    const WexFastModel *tables=wex_fast_models[nm-wex_nr2_models];
                    if(tables&&wex_fast_wanted()){
                        static const WexFastOptions one={1,1,WEX_FAST_LANES,1};
                        err=wex_fast_decode_record(e,record,cap,nm,tables,&one);
                    } else err=wex_decode_nr2_record(e,record,cap,nm);
                } else err=wex_decode_nr2_record(e,record,cap,nm);
            }
        } else {
            err=wex_decode_record(e,record,cap);
        }
        if(err){
            fprintf(stderr,"[qwen38] %s record of layer %d expert %d does not decode on CPU (corrupt container)\n",
                    e->flags==WEX_ENTRY_WNR4?"WNR4":"WNR3",layer,expert);
            exit(1);
        }
        return;
    }
#endif
    if(coli_wex_decode_record(e,record,(size_t)m->x4->record_bytes)){
        fprintf(stderr,"[qwen38] %s record of layer %d expert %d does not decode (corrupt container)\n",
                e->flags==WEX_ENTRY_WNR4?"WNR4":"WNR3",layer,expert);
        exit(1);
    }
}

/* One miss into the slot's own slab. Safe from the parallel batch loader: every job owns a
 * distinct slot, and a read is positional. defer = 1 leaves a WNR3 record undecoded in the
 * slab's tail for the load wave's single helper call (q38_mx4_decode_wave). alone = 1: no other
 * miss reads beside this one, so COLI_WEX_STRIPE may give it a second drive. */
static void q38_mx4_load_ex(Model *m,int layer,int expert,Slot *slot,int defer,int alone,uint8_t *comp_dst) {
    Q38Int4Experts *x=m->x4;
    if(!slot->int4_slab||slot->int4_slab_bytes!=x->record_bytes){
        q38_slab_unpin(slot);
        /* aligned: an int4 record's stored bytes run to its next page */
        void *replacement=realloc(slot->int4_slab,(size_t)wex4_align((uint64_t)x->record_bytes)+WEX_ALIGN);
        if(!replacement){fprintf(stderr,"OOM MXFP4 expert record\n");exit(1);}
        slot->int4_slab=replacement;slot->int4_slab_bytes=x->record_bytes;
    }
    uint8_t *record=q38_mx4_record(slot);
    if(x->mx)q38_mx4_bind(m,slot,record); else q38_bind_int4_record(m,slot,record);
    if(x->wex_n){
        int64_t at=(int64_t)layer*m->c.experts+expert;
        const WexEntry *e=q38_mx4_entry(m,layer,expert);
        size_t tail=wex_record_read_offset(e);
        uint8_t *rd_buf=(comp_dst&&defer&&e->flags&&e->flags!=WEX_ENTRY_WNR4_I4)?comp_dst:(record+tail);
        uint32_t h=(uint32_t)at*2654435761u;int hv=(int)((h>>16)&255),r=0;
        while(hv>=x->wex_cut[r])r++;
        int s=(r+1)%x->wex_n;
        int64_t cut=alone&&x->wex_stripe?q38_wex_stripe_cut(x->wex_cut,r,s,(int64_t)e->total_bytes):0;
        int bad=cut?q38_wex_read2(x->wex_fd[r],x->wex_fd[s],rd_buf,(int64_t)e->total_bytes,cut,(int64_t)e->file_offset):
                    q38_wex_read(x->wex_fd[r],rd_buf,e->total_bytes,(int64_t)e->file_offset)?1:0;
        if(bad){
            int drive=bad==2?s:r;int64_t where=(int64_t)e->file_offset+(bad==2?cut:0);   /* the half that failed */
            unsigned long code=0;
#ifdef _WIN32
            code=(unsigned long)compat_pread_lasterr;
#endif
            fprintf(stderr,"[qwen38] WEX read of layer %d expert %d failed (drive %d, offset %lld%s): %s (Windows error %lu)\n",
                    layer,expert,drive,(long long)where,cut?", striped":"",strerror(errno),code);exit(1);
        }
        unsigned char layout=cut?2u:1u;   /* a striped read takes its tail from another drive */
        if(x->wex_sha&&!(__atomic_load_n(&x->wex_seen[at],__ATOMIC_RELAXED)&layout)){
            unsigned char digest[32];
            wex4_sha256(rd_buf,e->total_bytes,digest);
            if(memcmp(digest,x->wex_sha+(size_t)at*32u,32u)){
                fprintf(stderr,"[qwen38] WEX4 record of layer %d expert %d (drive %d%s) does not match its SHA-256 "
                               "(COLI_WEX_VERIFY=1): corrupt container\n",layer,expert,r,cut?", striped":"");
                exit(1);
            }
            __atomic_fetch_or(&x->wex_seen[at],layout,__ATOMIC_RELAXED);
        }
        if(!e->flags)return;
        if(e->flags==WEX_ENTRY_WNR4_I4){
            if(e->total_bytes<64u||wex_read_u32_le(rd_buf)!=0x34524e57u||
               wex_read_u32_le(rd_buf+8u)!=e->scale_offsets[0]||rd_buf[12u]!=3u||rd_buf[13u]!=0u){
                fprintf(stderr,"[qwen38] WNR4-I4 record at layer %d expert %d header/owner mismatch (corrupt container)\n",
                        layer,expert);exit(1);
            }
            if(!defer)q38_mx4_decode(m,layer,expert,record);
            return;
        }
        if(!wex_nr3_owner_ok(e,rd_buf,(uint32_t)layer,(uint32_t)expert,x->wex_flags)){
            fprintf(stderr,"[qwen38] %s record at layer %d expert %d belongs to another expert (corrupt container)\n",
                    e->flags==WEX_ENTRY_WNR4?"WNR4":"WNR3",layer,expert);exit(1);
        }
        if(!defer)q38_mx4_decode(m,layer,expert,record);
        return;
    }
    for(int k=0;k<3;k++)
        for(int scale=0;scale<2;scale++){
            st_tensor *t=q38_mx4_quark_tensor(m,x,layer,expert,k,scale);
            int64_t off=scale?x->mx_scale_off[q38_mx4_matrix[k]]:x->mx_weight_off[q38_mx4_matrix[k]];
            if(!t){fprintf(stderr,"Quark MXFP4 tensor of layer %d expert %d changed after attach\n",layer,expert);exit(1);}
            st_read_range_raw_cap(&x->S,t->fd,t->off,t->nbytes,record+off,x->mx_raw-off,1,
                                  "pread Qwen3.8 Quark MXFP4 expert");
        }
}
static void q38_mx4_load(Model *m,int layer,int expert,Slot *slot,int defer,int alone) {
    q38_mx4_load_ex(m,layer,expert,slot,defer,alone,NULL);
}

/* 1 when a load wave of n misses reads every WNR3, WNR4 or WNR4-I4 record first and decodes them all in one
 * helper call (feature 32 for WNR3, feature 64+32 for WNR4, feature 128 for WNR4-I4) */
static int q38_mx4_wave(const Model *m,int n) {
    if(n<=1||!m->x4)return 0;
    if(__atomic_load_n(&g_q38_dm_cpu_decode,__ATOMIC_ACQUIRE)>0){
        /* Under CUDA chain WDDM spin, batch CPU WNR4-MX misses outside the read parallel region
         * so wnr4_decode_batch() uses all CPU cores instead of starving cores at nth=1. */
        return m->x4->mx && m->x4->nr4;
    }
    if(m->x4->mx){
        if(m->x4->nr4)return coli_wex_cuda_nr4_available()&&coli_wex_cuda_batch_host_available();
        return m->x4->nr3&&coli_wex_cuda_nr3_available()&&coli_wex_cuda_batch_host_available();
    }
    return m->x4->nr4_i4&&coli_wex_cuda_nr4_i4_available();
}

/* Multi-layer wave decode: layers != NULL gives each item's layer, else all belong to `layer`.
 * Each record sits in its own slot's tail, and the helper copies it to the device before it
 * copies the slab back over it (one lane's streams, in order). A record the helper did not
 * decode may have a half-written slab: it is read and decoded again alone. */
static void q38_mx4_decode_wave_ex(Model *m,int layer,const int *layers,int n,const int *experts,Slot *const *slots,uint8_t *const *comp_src) {
    if(m->x4&&m->x4->nr4_i4){
        static int said_i4;
        if(!__atomic_exchange_n(&said_i4,1,__ATOMIC_RELAXED))
            fprintf(stderr,"[qwen38] WNR4-I4: each load wave's records decode on the GPU in one helper call (feature 128)\n");
        const Cfg *c=&m->c;
        const uint32_t rows[3]={(uint32_t)c->inter,(uint32_t)c->inter,(uint32_t)c->hidden};
        const uint32_t cols[3]={(uint32_t)c->hidden,(uint32_t)c->hidden,(uint32_t)c->inter};
        const unsigned char *rec_stk[64];
        size_t tot_stk[64];
        uint32_t own_stk[64];
        unsigned char *dst_stk[64];
        int st_stk[64],job_stk[64];
        const int heap=n>64;
        const unsigned char **records=heap?(const unsigned char**)calloc((size_t)n,sizeof(*records)):rec_stk;
        size_t *totals=heap?(size_t*)calloc((size_t)n,sizeof(*totals)):tot_stk;
        uint32_t *owners=heap?(uint32_t*)calloc((size_t)n,sizeof(*owners)):own_stk;
        unsigned char **dst=heap?(unsigned char**)calloc((size_t)n,sizeof(*dst)):dst_stk;
        int *status=heap?(int*)calloc((size_t)n,sizeof(*status)):st_stk;
        int *job=heap?(int*)calloc((size_t)n,sizeof(*job)):job_stk,k=0;
        if(!records||!totals||!owners||!dst||!status||!job){fprintf(stderr,"OOM WNR4-I4 decode wave\n");exit(1);}
        for(int i=0;i<n;i++){
            int li=layers?layers[i]:layer;
            const WexEntry *e=q38_mx4_entry(m,li,experts[i]);
            if(e->flags!=WEX_ENTRY_WNR4_I4)continue;
            uint8_t *record=q38_mx4_record(slots[i]);
            records[k]=record+wex_record_read_offset(e);totals[k]=e->total_bytes;
            owners[k]=e->scale_offsets[0];dst[k]=record;job[k++]=i;
        }
        for(int j=0;j<k;j++) status[j]=-1;
        if(k&&coli_wex_decode_wnr4_i4_batch_to_host(k,3u,rows,cols,0u,records,totals,owners,0,dst,status))
            for(int j=0;j<k;j++)
                if(status[j]){
                    int ji=job[j];
                    q38_mx4_load(m,layers?layers[ji]:layer,experts[ji],slots[ji],0,0);
                }
        if(heap){free(records);free(totals);free(owners);free(dst);free(status);free(job);}
        return;
    }
    if(__atomic_load_n(&g_q38_dm_cpu_decode,__ATOMIC_ACQUIRE)>0&&m->x4&&m->x4->mx&&m->x4->nr4){
        /* CPU batch WNR4-MX decode across all OpenMP threads (avoids nth=1 starvation on multi-miss layers) */
        const size_t cap=(size_t)m->x4->record_bytes;
        static unsigned char *wave_comp; static size_t wave_comp_cap;
        const unsigned char *rec_stk[64];
        size_t tot_stk[64];
        uint32_t own_stk[64], st_stk[64];
        unsigned char *dst_stk[64];
        int job_stk[64];
        const int heap=n>64;
        const unsigned char **recs=heap?(const unsigned char**)calloc((size_t)n,sizeof(*recs)):rec_stk;
        size_t *totals=heap?(size_t*)calloc((size_t)n,sizeof(*totals)):tot_stk;
        uint32_t *owners=heap?(uint32_t*)calloc((size_t)n,sizeof(*owners)):own_stk;
        unsigned char **outs=heap?(unsigned char**)calloc((size_t)n,sizeof(*outs)):dst_stk;
        uint32_t *st=heap?(uint32_t*)calloc((size_t)n,sizeof(*st)):st_stk;
        int *job=heap?(int*)calloc((size_t)n,sizeof(*job)):job_stk;
        if(!recs||!totals||!owners||!outs||!st||!job){fprintf(stderr,"OOM WNR4 CPU wave\n");exit(1);}
        const Wnr4Model *wm=NULL;
        Wnr4Geo geo;
        int has_geo=0, k=0;
        size_t need_comp=0;
        if(!comp_src){
            for(int i=0;i<n;i++){
                int li=layers?layers[i]:layer;
                const WexEntry *e=q38_mx4_entry(m,li,experts[i]);
                if(wex_entry_is_wnr4(e)) need_comp+=(size_t)e->total_bytes;
            }
            if(need_comp>wave_comp_cap){
                unsigned char *nb=(unsigned char*)realloc(wave_comp,need_comp);
                if(nb){ wave_comp=nb; wave_comp_cap=need_comp; }
            }
        }
        size_t comp_off=0;
        for(int i=0;i<n;i++){
            int li=layers?layers[i]:layer;
            const WexEntry *e=q38_mx4_entry(m,li,experts[i]);
            if(!e->flags) continue;
            uint8_t *record=q38_mx4_record(slots[i]);
            const unsigned char *src=comp_src?comp_src[i]:(record+wex_record_read_offset(e));
            size_t at=comp_src?0:wex_record_read_offset(e);
            const Wnr4Model *em=(wex_entry_is_wnr4(e)&&(comp_src||(at&&at<=cap&&e->total_bytes<=cap-at))&&e->total_bytes>=WNR4_HEADER_BYTES)
                                ? wex_wnr4_find(wex_read_u32_le(src+4u),NULL) : NULL;
            Wnr4Geo egeo; uint64_t raw=0, aligned_raw=0;
            int ok=em&&!wex_entry_raw_sizes(e,&raw,&aligned_raw)&&aligned_raw<=cap&&!wex_wnr4_geo_kind(e,em->kind,&egeo);
            if(ok&&!wm){ wm=em; geo=egeo; has_geo=1; }
            else if(ok&&(em!=wm||memcmp(&geo,&egeo,sizeof(geo))!=0)) ok=0;
            if(!ok||(!comp_src&&wave_comp_cap<comp_off+(size_t)e->total_bytes)){
                q38_mx4_decode(m,li,experts[i],record);
                continue;
            }
            if(!comp_src){
                memcpy(wave_comp+comp_off,src,(size_t)e->total_bytes);
                recs[k]=wave_comp+comp_off;
                comp_off+=(size_t)e->total_bytes;
            } else {
                recs[k]=src;
            }
            totals[k]=(size_t)e->total_bytes;
            owners[k]=wex_read_u32_le(recs[k]+8u);
            outs[k]=record;
            st[k]=WNR4_ERR_STRUCT;
            job[k++]=i;
        }
        if(k&&has_geo){
            int nth=4;
#ifdef _OPENMP
            int mt=omp_get_max_threads();
            nth=mt>16?16:(mt<4?4:mt);
#endif
            if(wnr4_decode_batch(wm,&geo,k,recs,totals,owners,outs,st,nth)){
                for(int j=0;j<k;j++)
                    if(st[j]){
                        int ji=job[j];
                        q38_mx4_load(m,layers?layers[ji]:layer,experts[ji],slots[ji],0,0);
                    }
            }
        }
        if(heap){free(recs);free(totals);free(owners);free(outs);free(st);free(job);}
        return;
    }
    const int use_scratch=comp_src!=NULL&&coli_wex_cuda_batch_host_scratch_available();
    static int said;
    if(!__atomic_exchange_n(&said,1,__ATOMIC_RELAXED))
        fprintf(stderr,"[qwen38] %s: each load wave's records decode on the GPU in one helper call (feature %s)\n",
                m->x4&&m->x4->nr4?"WNR4":"WNR3",
                m->x4&&m->x4->nr4?(use_scratch?"64+256":"64+32"):(use_scratch?"256":"32"));
    const WexEntry *ent_stk[64];
    const unsigned char *rec_stk[64];
    unsigned char *dst_stk[64];
    int st_stk[64],job_stk[64];
    const int heap=n>64;
    const WexEntry **entries=heap?(const WexEntry**)calloc((size_t)n,sizeof(*entries)):ent_stk;
    const unsigned char **records=heap?(const unsigned char**)calloc((size_t)n,sizeof(*records)):rec_stk;
    unsigned char **dst=heap?(unsigned char**)calloc((size_t)n,sizeof(*dst)):dst_stk;
    int *status=heap?(int*)calloc((size_t)n,sizeof(int)):st_stk;
    int *job=heap?(int*)calloc((size_t)n,sizeof(int)):job_stk,k=0;
    if(!entries||!records||!dst||!status||!job){fprintf(stderr,"OOM WNR decode wave\n");exit(1);}
    for(int i=0;i<n;i++){
        int li=layers?layers[i]:layer;
        const WexEntry *e=q38_mx4_entry(m,li,experts[i]);
        if(!e->flags)continue;
        uint8_t *record=q38_mx4_record(slots[i]);
        entries[k]=e;records[k]=comp_src?comp_src[i]:(record+wex_record_read_offset(e));dst[k]=record;job[k++]=i;
    }
    for(int j=0;j<k;j++) status[j]=-1;
    int failed=k?(use_scratch?coli_wex_cuda_decode_batch_to_host_scratch(k,entries,records,0,dst,status)
                             :coli_wex_cuda_decode_batch_to_host(k,entries,records,0,dst,status)):0;
    if(failed)
        for(int j=0;j<k;j++)
            if(status[j]){
                int ji=job[j];
                q38_mx4_load(m,layers?layers[ji]:layer,experts[ji],slots[ji],0,0);
            }
    if(heap){free(entries);free(records);free(dst);free(status);free(job);}
}
static void q38_mx4_decode_wave(Model *m,int layer,int n,const int *experts,Slot *const *slots) {
    q38_mx4_decode_wave_ex(m,layer,NULL,n,experts,slots,NULL);
}

static void q38_mx4_free(Q38Int4Experts *x) {
    for(int r=0;r<x->wex_n;r++)close(x->wex_fd[r]);
    if(x->wex_entry)compat_aligned_free(x->wex_entry);
    free(x->wex_seen);
}

/* Q38_FP8_WEX (Q38Fp8Wex in qwen38_core.h): the header page and the index are validated (wex4.h:
 * hashes, tiling, every range inside the file), then every expert of the model's layers is looked
 * up by its gate weight's name: one RAW record of exactly its six tensors in the converter's
 * order and this geometry, the scales one float dtype for the whole file. Anything else is
 * refused, never a quiet fall back to the snapshot. */
static void q38_fp8_wex_refuse(const char *path,const char *why) {
    fprintf(stderr,"[qwen38] FP8 experts from %s: %s -- refusing (unset Q38_FP8_WEX for the snapshot's "
                   "own experts)\n",path,why);
    exit(1);
}
static void q38_fp8_wex_attach(Model *m) {
    const char *path=q38_mx4_env("Q38_FP8_WEX");
    if(!path)return;
    if(m->x4)q38_fp8_wex_refuse(path,"MXFP4 or int4-g64 experts are attached too (COLI_WEX_PATH, Q38_MXFP4_DIR, "
                                     "or the sidecar: Q38_EXPERT_INT4=0)");
    if(!m->native_fp8)q38_fp8_wex_refuse(path,"it needs the native FP8 path (Q38_NATIVE_FP8=1)");
    Cfg *c=&m->c;
    static const char *proj[3]={"gate_proj","up_proj","down_proj"};
    const int64_t rows[3]={c->inter,c->inter,c->hidden},cols[3]={c->hidden,c->hidden,c->inter};
    Q38Fp8Wex *w=(Q38Fp8Wex*)calloc(1,sizeof(*w));
    void *page=NULL,*index=NULL;Wex4Header h;Wex4View v;
    if(!w||!(w->off=(int64_t*)malloc((size_t)c->layers*c->experts*sizeof(int64_t)))){fprintf(stderr,"OOM FP8 WEX4 index\n");exit(1);}
    w->fd=open(path,O_RDONLY|O_BINARY);w->dfd=q38_wex_open(path);w->scale_dtype=-1;
    if(w->fd<0)q38_fp8_wex_refuse(path,"cannot be opened");
    w->size=q38_wex_fsize(w->fd);
    if(posix_memalign(&page,WEX_ALIGN,WEX_ALIGN)||w->size<WEX_ALIGN||pread(w->fd,page,WEX_ALIGN,0)!=WEX_ALIGN||
       wex4_parse_header((const unsigned char*)page,(uint64_t)w->size,&h))
        q38_fp8_wex_refuse(path,"is not a WEX4 container (header page refused)");
    size_t index_len=(size_t)wex4_align(h.index_bytes);
    if(posix_memalign(&index,WEX_ALIGN,index_len+WEX_ALIGN)||
       pread(w->fd,index,index_len,(off_t)h.index_offset)!=(ssize_t)index_len||
       wex4_open(&h,(const unsigned char*)index,index_len,&v))
        q38_fp8_wex_refuse(path,"its index is refused (hash, layout or a range outside the file)");
    for(int64_t i=0;i<(int64_t)c->layers*c->experts;i++)w->off[i]=-1;
    for(int layer=m->range_begin;layer<m->range_end&&layer<c->layers;layer++)
        for(int expert=0;expert<c->experts;expert++){
            char why[200],suffix[192],name[320];
            Wex4Tensor t;Wex4Record rec;int64_t first=-1,at=0;
            snprintf(why,sizeof why,"layer %d expert %d is not one RAW record of its gate/up/down F8_E4M3 weights "
                     "then their float block scales, of this geometry",layer,expert);
            for(int k=0;k<6;k++){
                snprintf(suffix,sizeof suffix,"mlp.experts.%d.%s.%s",expert,proj[k%3],k<3?"weight":"weight_scale_inv");
                q38_name(m,name,sizeof name,layer,suffix);
                size_t len=strlen(name);
                if(!k){
                    first=wex4_find(&v,(const unsigned char*)name,len);
                    if(first<0||first+6>(int64_t)h.tensors)q38_fp8_wex_refuse(path,why);
                    wex4_get_tensor(&v,(uint32_t)first,&t);
                    wex4_get_record(&v,t.record,&rec);
                    if(rec.codec!=WEX4_CODEC_RAW||rec.tensor_count!=6u||rec.first_tensor!=(uint32_t)first)q38_fp8_wex_refuse(path,why);
                }
                wex4_get_tensor(&v,(uint32_t)(first+k),&t);
                int dtype=k<3?(t.dtype==5u?4:-1):t.dtype==10u?0:t.dtype==9u?1:t.dtype==13u?2:-1;   /* wex4 codes -> st.h */
                int64_t r=k<3?rows[k%3]:fp8_nblk(rows[k%3]),cl=k<3?cols[k%3]:fp8_nblk(cols[k%3]);
                if(k==3&&w->scale_dtype<0)w->scale_dtype=dtype;
                if(dtype<0||(k>=3&&dtype!=w->scale_dtype)||t.name_len!=len||memcmp(t.name,name,len)||t.rank!=2u||
                   t.shape[0]!=(uint64_t)r||t.shape[1]!=(uint64_t)cl||t.record_count!=1u||(int64_t)t.offset!=at||
                   (int64_t)t.nbytes!=r*cl*st_dtype_esz(dtype))
                    q38_fp8_wex_refuse(path,why);
                at+=(int64_t)t.nbytes;
            }
            if((int64_t)rec.decoded!=at)q38_fp8_wex_refuse(path,why);
            w->off[(int64_t)layer*c->experts+expert]=(int64_t)rec.offset;
        }
    char root[65];
    for(int i=0;i<32;i++)snprintf(root+i*2,3,"%02x",h.root[i]);
    compat_aligned_free(page);compat_aligned_free(index);
    m->fw=w;
    fprintf(stderr,"[qwen38] FP8 experts from WEX4 %s (root %s): one read per miss, %s scales from the records; "
                   "the MTP head keeps the snapshot's\n",path,root,w->scale_dtype==0?"BF16":w->scale_dtype==1?"F16":"F32");
}
#endif /* COLI_QWEN38_WEX_H */
