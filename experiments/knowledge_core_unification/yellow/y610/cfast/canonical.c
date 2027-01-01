#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <openssl/sha.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Detached exact data-only visitor. No state persists across a digest call. */
static PyObject *Unsupported;
typedef struct {PyObject *leaf_cb; PyObject *tensor_type; PyObject *leaf_cache;} Ctx;
typedef struct {unsigned char digest[SHA256_DIGEST_LENGTH]; PyObject *key,*val; Py_ssize_t order;} Entry;

static void be64(unsigned char out[8], uint64_t n){for(int i=7;i>=0;i--){out[i]=(unsigned char)(n&255);n>>=8;}}
static int put(SHA256_CTX *h,unsigned char tag,const void *raw,size_t n){
 unsigned char l[8];be64(l,(uint64_t)n);
 if(!SHA256_Update(h,&tag,1)||!SHA256_Update(h,l,8)||(n&&!SHA256_Update(h,raw,n))){PyErr_SetString(PyExc_RuntimeError,"SHA256 update failed");return -1;}return 0;
}
static int unsupported(const char *msg){PyErr_SetString(Unsupported,msg);return -1;}
static int visit(Ctx*,SHA256_CTX*,PyObject*,int);
static int cmp_entry(const void *p,const void *q){const Entry *a=p,*b=q;int c=memcmp(a->digest,b->digest,SHA256_DIGEST_LENGTH);if(c)return c;return (a->order>b->order)-(a->order<b->order);}

static int body(Ctx *ctx,SHA256_CTX *h,PyObject *v,int key){
 if(v==Py_None)return put(h,'n',NULL,0);
 if(PyBool_Check(v)){char b=(v==Py_True?'1':'0');return put(h,'b',&b,1);}
 if(PyLong_CheckExact(v)){
  PyObject *s=PyObject_Str(v);if(!s)return -1;Py_ssize_t n;const char *p=PyUnicode_AsUTF8AndSize(s,&n);int r=p?put(h,'i',p,(size_t)n):-1;Py_DECREF(s);return r;
 }
 if(PyFloat_CheckExact(v)){
  double d=PyFloat_AS_DOUBLE(v);uint64_t bits;unsigned char raw[8];memcpy(&bits,&d,8);be64(raw,bits);return put(h,'f',raw,8);
 }
 if(PyUnicode_CheckExact(v)){Py_ssize_t n;const char *p=PyUnicode_AsUTF8AndSize(v,&n);return p?put(h,'s',p,(size_t)n):-1;}
 if(PyBytes_CheckExact(v))return put(h,'y',PyBytes_AS_STRING(v),(size_t)PyBytes_GET_SIZE(v));
 if(PyTuple_CheckExact(v)||(!key&&PyList_CheckExact(v))){
  int tuple=PyTuple_CheckExact(v);Py_ssize_t n=tuple?PyTuple_GET_SIZE(v):PyList_GET_SIZE(v);unsigned char raw[8];be64(raw,(uint64_t)n);
  if(put(h,tuple?'q':'l',raw,8)<0)return -1;
  for(Py_ssize_t i=0;i<n;i++){
   if(!tuple&&PyList_GET_SIZE(v)!=n)return unsupported("list changed during digest");
   PyObject *child=tuple?PyTuple_GET_ITEM(v,i):PyList_GET_ITEM(v,i);Py_INCREF(child);
   int r=visit(ctx,h,child,key);Py_DECREF(child);if(r<0)return -1;
  }
  if(!tuple&&PyList_GET_SIZE(v)!=n)return unsupported("list changed during digest");
  return 0;
 }
 if(!key&&PyDict_CheckExact(v)){
  Py_ssize_t n=PyDict_Size(v);unsigned char raw[8];be64(raw,(uint64_t)n);if(put(h,'d',raw,8)<0)return -1;
  if(!n)return 0;
  if((size_t)n>SIZE_MAX/sizeof(Entry)){PyErr_NoMemory();return -1;}
  Entry *e=PyMem_Malloc((size_t)n*sizeof(Entry));if(!e){PyErr_NoMemory();return -1;}
  Py_ssize_t pos=0,i=0,held=0;PyObject *k,*x;int ret=-1;
  while(PyDict_Next(v,&pos,&k,&x)){
   if(i>=n){unsupported("dictionary changed during digest");goto end;}
   SHA256_CTX kh;if(!SHA256_Init(&kh)){PyErr_SetString(PyExc_RuntimeError,"SHA256 init failed");goto end;}
   if(visit(ctx,&kh,k,1)<0)goto end;
   if(!SHA256_Final(e[i].digest,&kh)){PyErr_SetString(PyExc_RuntimeError,"SHA256 final failed");goto end;}
   e[i].key=k;e[i].val=x;e[i].order=i;Py_INCREF(k);Py_INCREF(x);i++;held++;
  }
  if(i!=n){unsupported("dictionary changed during digest");goto end;}
  qsort(e,(size_t)n,sizeof(Entry),cmp_entry);
  for(i=0;i<n;i++)if(visit(ctx,h,e[i].key,1)<0||visit(ctx,h,e[i].val,0)<0)goto end;
  if(PyDict_Size(v)!=n){unsupported("dictionary changed during digest");goto end;}
  ret=0;
 end:for(Py_ssize_t j=0;j<held;j++){Py_DECREF(e[j].key);Py_DECREF(e[j].val);}PyMem_Free(e);return ret;
 }
 if(!key){
  /* The Python native leaf callback retains exact _tensor_chunks, dtype/shape,
     lazy-view and unsupported-layout semantics. Per-call identical object cache. */
  if(Py_TYPE(v)==(PyTypeObject*)ctx->tensor_type){
   PyObject *id=PyLong_FromVoidPtr(v);if(!id)return -1;
   PyObject *bytes=PyDict_GetItemWithError(ctx->leaf_cache,id);if(!bytes&&PyErr_Occurred()){Py_DECREF(id);return -1;}
   if(bytes){Py_INCREF(bytes);}else{
    bytes=PyObject_CallOneArg(ctx->leaf_cb,v);if(!bytes){Py_DECREF(id);return -1;}
    if(!PyBytes_CheckExact(bytes)){Py_DECREF(bytes);Py_DECREF(id);return unsupported("non-native tensor payload");}
    if(PyDict_SetItem(ctx->leaf_cache,id,bytes)<0){Py_DECREF(bytes);Py_DECREF(id);return -1;}
   }
   Py_DECREF(id);int r=put(h,'t',PyBytes_AS_STRING(bytes),(size_t)PyBytes_GET_SIZE(bytes));Py_DECREF(bytes);return r;
  }
 }
 return unsupported("non-exact builtin runtime type or key; use full reference");
}
static int visit(Ctx *ctx,SHA256_CTX *h,PyObject *v,int key){
 if(Py_EnterRecursiveCall(" in exact hash visitor"))return -1;
 int r=body(ctx,h,v,key);Py_LeaveRecursiveCall();return r;
}
static PyObject *fast_digest(PyObject *self,PyObject *args){
 (void)self;PyObject *v,*cb,*tt;if(!PyArg_ParseTuple(args,"OOO",&v,&cb,&tt))return NULL;
 if(!PyCallable_Check(cb)||!PyType_Check(tt)){PyErr_SetString(PyExc_TypeError,"tensor callback required");return NULL;}
 Ctx ctx={cb,tt,PyDict_New()};if(!ctx.leaf_cache)return NULL;
 SHA256_CTX h;unsigned char out[SHA256_DIGEST_LENGTH];static const char domain[]="ziwago.trainer-handoff.data.v1\0";
 if(!SHA256_Init(&h)||!SHA256_Update(&h,domain,sizeof(domain)-1)){Py_DECREF(ctx.leaf_cache);PyErr_SetString(PyExc_RuntimeError,"SHA256 init failed");return NULL;}
 int r=visit(&ctx,&h,v,0);Py_DECREF(ctx.leaf_cache);if(r<0)return NULL;
 if(!SHA256_Final(out,&h)){PyErr_SetString(PyExc_RuntimeError,"SHA256 final failed");return NULL;}
 char hex[65];const char *map="0123456789abcdef";for(int i=0;i<32;i++){hex[2*i]=map[out[i]>>4];hex[2*i+1]=map[out[i]&15];}hex[64]='\0';return PyUnicode_FromStringAndSize(hex,64);
}
static PyMethodDef methods[]={{"digest",fast_digest,METH_VARARGS,"exact private per-call canonical digest"},{NULL,NULL,0,NULL}};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_canonical",NULL,-1,methods,NULL,NULL,NULL,NULL};
PyMODINIT_FUNC PyInit__canonical(void){PyObject *m=PyModule_Create(&module);if(!m)return NULL;Unsupported=PyErr_NewException("_canonical.Unsupported",PyExc_ValueError,NULL);if(!Unsupported||PyModule_AddObjectRef(m,"Unsupported",Unsupported)<0){Py_XDECREF(Unsupported);Py_DECREF(m);return NULL;}return m;}
