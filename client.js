/**
 * dsh-supermemory-plugin —— 浏览器半侧：设置面板
 *
 * 约定（非 ESM，自注册脚本）：
 *   window.__ModuleLoader__.load({ id, factory })
 *   id 必须等于 package.json 的 name
 *   factory 返回 Cordis 插件三件套
 *
 * 配置读写走 DSH 原生 settings 服务（describe/update），
 * 因为表单要展示的正是插件 Config 里那些 volatile 字段。
 * 任何一步拿不到就降级成只读提示，绝不把页面搞崩。
 */

window.__ModuleLoader__.load({
  id: 'dsh-supermemory-plugin',
  factory: (require) => {
    const React = require('react')
    const h = React.createElement
    const { useState, useEffect, useCallback, useRef } = React

    const API = '/api/memory-agent'
    const NS = 'dsh-supermemory-plugin'    /* ── 与宿主通信 ── */

    /**
     * 一次请求。错误对象保留 code / hint / retryable：后端已经把「是什么、
     * 能不能自动恢复、该怎么办」随错误下发，前端只负责展示和重试。
     */
    async function call(path, init, { acceptFailedResult = false } = {}) {
      let res
      try {
        res = await fetch(API + path, { credentials: 'same-origin', ...init })
      } catch (cause) {
        const err = new Error('接口无响应：' + (cause?.message || cause))
        err.code = 'NETWORK'
        err.retryable = true
        err.hint = 'DSH 宿主可能刚重启或网络瞬断；稍后会自动重试'
        throw err
      }
      const parsed = await res.json().catch(() => null)
      const data = parsed && typeof parsed === 'object' ? parsed : {}
      if (res.ok && data !== parsed) {
        const err = new Error('接口返回了无法读取的数据，请重试。')
        err.code = 'INVALID_RESPONSE'
        throw err
      }
      if (!res.ok || (!acceptFailedResult && data.ok === false)) {
        const err = new Error(data.error || `HTTP ${res.status}`)
        err.code = data.code
        err.hint = data.hint
        err.retryable = data.retryable === true || data.code === 'NETWORK'
        err.status = res.status
        if (!err.hint && err.code === 'DISPOSED') {
          err.hint = '记忆桥刚被插件重载回收；后端会尝试自动重建，点重试即可'
        }
        throw err
      }
      return data
    }

    /** GET 专用自动重试：只对后端标记 retryable 的错误重试，写操作绝不自动重放。 */
    async function callRetry(path, init, { tries = 3, delays = [500, 1500] } = {}) {
      let last
      for (let i = 0; i < tries; i++) {
        try {
          return await call(path, init)
        } catch (err) {
          last = err
          if (!err.retryable || i === tries - 1) throw err
          await new Promise((resolve) => setTimeout(resolve, delays[i] || 2000))
        }
      }
      throw last
    }

    /** 给 /memory/* 接口追加 userId；空串表示跟随当前配置。 */
    function withUserParam(path, userId) {
      const uid = String(userId || '').trim()
      if (!uid) return path
      const sep = path.includes('?') ? '&' : '?'
      return path + sep + 'userId=' + encodeURIComponent(uid)
    }

    /* ── 样式 ── */

    const CSS = `
[data-ma-page],[data-ma-x=root]{
  --ma-fill:var(--dsw-alias-button-primary-fill,CanvasText);
  --ma-on-fill:var(--dsw-alias-label-primary-foreground,Canvas);
  --ma-edge:var(--dsw-alias-border-l2,rgba(128,128,128,.25));
  --ma-focus:var(--dsw-focus-ring-color,var(--dsw-alias-brand-primary,Highlight));
  --ma-text:var(--dsw-alias-label-primary,CanvasText);
  --ma-muted:var(--dsw-alias-label-secondary,CanvasText);
  --ma-surface:var(--dsw-alias-bg-layer-1,Canvas);
  --ma-control-edge:color-mix(in srgb,var(--ma-text) 50%,transparent);
  --ma-warn:color-mix(in srgb,var(--ma-text) 72%,var(--dsw-alias-state-warn-primary,#ba7014));
  --ma-error:color-mix(in srgb,var(--ma-text) 65%,var(--dsw-alias-state-error-primary,#bb3434));
  --ma-success:color-mix(in srgb,var(--ma-text) 65%,var(--dsw-alias-state-success-primary,#17835f));
  color:var(--ma-text);color-scheme:light;accent-color:var(--ma-fill);
}
body[data-ds-dark-theme] :is([data-ma-page],[data-ma-x=root]){color-scheme:dark;
}
[data-ma-page]{display:flex;flex-direction:column;gap:16px;box-sizing:border-box;width:100%;max-width:800px;padding:2px 4px 16px;container-type:inline-size}
[data-ma-page]>[data-ma-sec]{padding:14px 0;border-top:1px solid var(--ma-edge)}
[data-ma-page] [data-ma-row]{flex-wrap:wrap}
[data-ma-models]{gap:12px}
[data-ma-models] [data-ch]{display:grid;gap:8px;min-width:0;padding:14px;border:1px solid var(--ma-edge);background:var(--ma-surface);border-radius:var(--dsw-radius-md,8px)}
[data-ma-model-header],[data-ma-model-current],[data-ma-model-actions]{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
[data-ma-model-header]{justify-content:space-between}
[data-ma-models] [data-ch] [data-ma-label]{font-weight:600}
[data-ma-model-current]{gap:6px 18px;color:var(--ma-muted);font-size:12px;overflow-wrap:anywhere}
[data-ma-model-current] strong{color:var(--ma-text);font-weight:550}
[data-ma-channel-fields]{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr) minmax(0,1fr);gap:10px;margin:4px 0}
[data-ma-channel-fields] label{display:grid;gap:4px;min-width:0;color:var(--ma-muted);font-size:12px}
[data-ma-channel-fields] input{min-width:0}
@container(max-width:560px){[data-ma-channel-fields]{grid-template-columns:minmax(0,1fr)}}
[data-ma-dialog]{position:fixed;inset:0;margin:auto;max-height:calc(100dvh - 32px);width:min(680px,calc(100vw - 32px));overflow:auto;
  background:var(--ma-surface);border:1px solid var(--ma-edge);border-radius:12px;padding:16px;box-shadow:var(--dsw-shadow-lv3,0 18px 40px #0004)}
[data-ma-dialog]:not([open]){display:none}
[data-ma-dialog]::backdrop{background:var(--dsw-alias-bg-mask-1,#0007)}
[data-ma-dialog-head]{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
[data-ma-dialog-head] h2{font-size:17px;margin:0;font-weight:600}
[data-ma-page] :is(input,button,select):focus-visible{outline:2px solid var(--ma-focus);outline-offset:2px}
[data-ma-sec]{display:flex;flex-direction:column;gap:10px}
[data-ma-h]{font-size:14px;font-weight:600;color:var(--dsw-alias-label-primary,inherit)}
[data-ma-row]{display:flex;align-items:center;gap:10px}
[data-ma-grow]{flex:1;min-width:0}
[data-ma-label]{font-size:13px;color:var(--dsw-alias-label-primary,inherit)}
[data-ma-note]{font-size:12px;line-height:1.5;color:var(--ma-muted)}
[data-ma-in]{width:100%;box-sizing:border-box;padding:7px 9px;border-radius:7px;font-size:13px;font-family:inherit;
  color:var(--dsw-alias-label-primary,inherit);background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.10));
  border:1px solid var(--ma-control-edge);outline:none}
[data-ma-in]:focus{border-color:var(--dsw-alias-brand-primary,#3b82f6)}
[data-ma-sw]{flex:none;width:38px;height:22px;border-radius:11px;border:1px solid var(--ma-edge);cursor:pointer;position:relative;padding:0;
  background:var(--dsw-alias-interactive-bg-hover,rgba(128,128,128,.35));transition:background .15s}
[data-ma-sw][data-on]{background:var(--ma-fill);border-color:var(--ma-fill)}
[data-ma-sw]:not([data-on]){border-color:var(--ma-control-edge)}
[data-ma-sw]:disabled{opacity:.4;cursor:not-allowed}
[data-ma-knob]{position:absolute;top:2px;left:2px;width:16px;height:16px;border-radius:8px;background:var(--dsw-alias-label-secondary,CanvasText);transition:transform .15s}
[data-ma-sw][data-on] [data-ma-knob]{transform:translateX(16px);background:var(--ma-on-fill)}
[data-ma-btn]{min-height:32px;padding:6px 11px;border-radius:7px;font-size:13px;font-family:inherit;cursor:pointer;
  color:var(--dsw-alias-label-primary,inherit);border:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.25));
  background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.12))}
[data-ma-btn]:not([data-primary]):hover:not(:disabled){background:var(--dsw-alias-interactive-bg-hover,rgba(128,128,128,.22))}
[data-ma-btn]:disabled{opacity:.45;cursor:not-allowed}
[data-ma-btn][data-primary]{background:var(--ma-fill);border-color:transparent;color:var(--ma-on-fill)}
[data-ma-btn][data-primary]:hover:not(:disabled){background:var(--dsw-alias-button-primary-hover,var(--ma-fill))}
[data-ma-btn]:active:not(:disabled){transform:translateY(1px)}
[data-ma-btn][data-primary]:disabled{opacity:1;color:var(--ma-muted);background:var(--dsw-alias-bg-layer-2,Canvas);border-color:var(--ma-edge)}
[data-ma-btn][data-danger]{color:var(--dsw-alias-state-error-primary,#e24b4a);border-color:var(--dsw-alias-state-error-primary,#e24b4a)}
[data-ma-card]{display:flex;flex-wrap:wrap;gap:16px;padding:12px 14px;border-radius:9px;
  background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.08));
  border:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.18))}
[data-ma-stat]{display:flex;flex-direction:column;gap:2px}
[data-ma-num]{font-size:17px;font-weight:500;color:var(--dsw-alias-label-primary,inherit)}
[data-ma-cap]{font-size:11px;color:var(--dsw-alias-label-tertiary,#9aa0a6)}
[data-ma-msg]{font-size:12px;line-height:1.55;padding:8px 10px;border-radius:7px;overflow-wrap:anywhere}
[data-ma-msg][data-kind=err]{color:var(--ma-error);background:rgba(226,75,74,.10)}
[data-ma-msg][data-kind=ok]{color:var(--ma-success);background:rgba(29,158,117,.10)}
[data-ma-dim]{opacity:.45;pointer-events:none}
[data-ma-pre]{margin:0;font-size:11px;line-height:16px;max-height:150px;overflow:auto;white-space:pre-wrap;
  font-family:var(--font-mono,monospace);color:var(--dsw-alias-label-secondary,#888)}
`

    /* ── 记忆浏览器 / 测试台样式 ── */

    const EXPLORER_CSS = [
'[data-ma-x=root]{display:flex;flex-direction:column;flex:1;height:100%;max-height:100%;min-height:0;overflow:hidden;container-type:inline-size;font-size:12px;color:var(--dsw-alias-label-primary,inherit);background:var(--dsw-alias-bg-base,transparent)}',
'[data-ma-x=hd]{display:flex;align-items:center;gap:12px;flex-wrap:wrap;padding:10px 16px;flex:none;border-bottom:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.18))}',
'[data-ma-x=ttl]{font-size:14px;font-weight:600;letter-spacing:.01em;white-space:nowrap}',
'[data-ma-x=panel]{display:flex;flex-direction:column;flex:1;min-height:0;min-width:0}',
'[data-ma-x=panel][hidden]{display:none}',
'[data-ma-x=badges]{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-left:auto}',
'[data-ma-x=userPick]{display:inline-flex;align-items:center;gap:6px;white-space:nowrap;font-size:11px;color:var(--dsw-alias-label-secondary,#888)}',
'[data-ma-x=userPick] select{width:auto;max-width:190px;padding:4px 7px;border-radius:6px;font-size:11px}',
'@container (max-width:620px){[data-ma-x=userPick] select{max-width:140px}}',
'[data-ma-badge]{display:inline-flex;align-items:center;gap:3px;padding:1px 6px;border-radius:999px;font-size:10px;line-height:16px;white-space:nowrap;color:var(--dsw-alias-label-secondary,#888);background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.12))}',
'[data-ma-badge][data-tone=ok]{color:var(--ma-success);background:rgba(29,158,117,.12)}',
'[data-ma-badge][data-tone=warn]{color:var(--ma-warn);background:rgba(217,119,6,.12)}',
'[data-ma-badge][data-tone=err]{color:var(--ma-error);background:rgba(226,75,74,.12)}',
'[data-ma-badge][data-tone=brand]{color:var(--dsw-alias-brand-primary,#3b82f6);background:rgba(59,130,246,.12)}',
'[data-ma-badge][data-tone=muted]{opacity:.75}',
'[data-ma-badge][data-click]{cursor:pointer;border:1px solid transparent}',
'[data-ma-badge][data-click]:hover{border-color:var(--dsw-alias-border-l2,rgba(128,128,128,.35));filter:brightness(1.15)}',
'[data-ma-x=bar]{display:flex;align-items:center;gap:8px;padding:10px 16px;flex:none;flex-wrap:wrap;border-bottom:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.12))}',
'[data-ma-seg]{display:inline-flex;align-self:flex-start;flex-wrap:wrap;max-width:100%;padding:2px;gap:2px;border-radius:8px;background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.10))}',
'[data-ma-seg] button{border:0;background:transparent;color:var(--dsw-alias-label-secondary,#888);font:inherit;font-size:12px;padding:5px 10px;border-radius:6px;cursor:pointer}',
'[data-ma-seg] button[data-on]{background:var(--dsw-alias-bg-layer-1,rgba(255,255,255,.14));color:var(--dsw-alias-label-primary,inherit);box-shadow:0 1px 2px rgba(0,0,0,.12)}',
'[data-ma-x=search]{flex:1 1 220px;min-width:0;box-sizing:border-box;min-height:34px;padding:6px 10px;border-radius:7px;font-size:13px;font-family:inherit;color:var(--dsw-alias-label-primary,inherit);background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.10));border:1px solid var(--ma-control-edge);outline:none}',
'[data-ma-x=search]:focus{border-color:var(--dsw-alias-brand-primary,#3b82f6)}',
'[data-ma-x=chip]{padding:2px 8px;border-radius:999px;font:inherit;font-size:11px;cursor:pointer;border:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.25));background:transparent;color:var(--dsw-alias-label-secondary,#888)}',
'[data-ma-x=chip][data-on]{border-color:transparent;background:var(--ma-fill);color:var(--ma-on-fill);font-weight:500}',
'[data-ma-x=embed]{flex:1;min-height:0;display:flex;flex-direction:column;gap:0}',
'html[data-ma-explorer] [data-composer-seat]{display:none!important}',
'html[data-ma-explorer] [data-conversation-scroll]{padding-bottom:0!important;overflow-y:auto!important;overscroll-behavior:contain}',
'[data-ma-x=count]{margin-left:auto;font-size:11px;color:var(--dsw-alias-label-tertiary,#9aa0a6);white-space:nowrap}',
'[data-ma-x=note]{display:flex;align-items:center;gap:8px;flex-wrap:wrap;flex:none;padding:6px 16px;font-size:12px;color:var(--ma-muted)}',
'[data-ma-x=autogen]{flex:none;max-height:34%;overflow:auto;margin:8px 16px 0;padding:8px 10px;border-radius:8px;background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.08));border:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.18))}',
'[data-ma-x=autogenH]{display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:11px;font-weight:500;margin-bottom:5px}',
'[data-ma-x=autogenItem]{display:flex;flex-direction:column;gap:2px;margin-top:4px;padding:5px 7px;border-radius:6px;background:var(--dsw-alias-bg-layer-1,rgba(128,128,128,.06))}',
'[data-ma-x=autogenCovered]{margin-top:6px;font-size:10px;line-height:15px;color:var(--dsw-alias-label-tertiary,#9aa0a6)}',
'[data-ma-x=err]{flex:none;margin:8px 16px 0;padding:7px 10px;border-radius:7px;font-size:11px;color:var(--ma-error);background:rgba(226,75,74,.10);word-break:break-all}',
'[data-ma-x=errTop]{font-size:12px;font-weight:500;line-height:17px}',
'[data-ma-x=errMeta]{margin-top:2px;font-size:10px;opacity:.85}',
'[data-ma-x=errHint]{margin-top:3px;font-size:11px;line-height:16px;opacity:.92}',
'[data-ma-x=errAct]{display:flex;gap:6px;margin-top:7px}',
'[data-ma-x=diag]{margin:7px 0 0;padding:7px 9px;border-radius:6px;max-height:180px;overflow:auto;white-space:pre-wrap;font-size:10px;line-height:15px;font-family:var(--font-mono,monospace);color:var(--dsw-alias-label-secondary,#888);background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.10))}',
'[data-ma-x=body]{flex:1;display:flex;min-height:0;overflow:hidden;gap:0}',
'[data-ma-x=list]{flex:1;scroll-padding:8px;min-width:0;overflow:auto;overscroll-behavior:contain;padding:8px 12px 16px;display:flex;flex-direction:column;gap:2px}',
'[data-ma-x=item]{display:flex;flex-direction:column;gap:5px;text-align:left;width:100%;box-sizing:border-box;padding:10px 11px;border-radius:8px;cursor:pointer;font:inherit;color:inherit;background:transparent;border:1px solid transparent}',
'[data-ma-x=item]:hover{background:var(--dsw-alias-interactive-bg-hover,rgba(128,128,128,.16))}',
'[data-ma-x=item][data-sel]{border-color:var(--dsw-alias-brand-primary,Highlight);background:var(--dsw-alias-interactive-bg-active,rgba(128,128,128,.14))}',
'[data-ma-x=itemTop]{display:flex;align-items:center;gap:6px;flex-wrap:wrap;min-width:0}',
'[data-ma-x=id]{font-family:var(--font-mono,monospace);font-size:10px;opacity:.7}',
'[data-ma-x=ent]{font-size:13px;font-weight:600;color:var(--dsw-alias-label-primary,inherit)}',
'[data-ma-x=val]{font-size:14px;line-height:1.5;color:var(--ma-text);display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;word-break:break-word}',
'[data-ma-x=meta]{font-size:12px;color:var(--ma-muted);word-break:break-word}',
'[data-ma-x=detail]{flex:none;width:390px;max-width:45%;overflow:auto;overscroll-behavior:contain;border-left:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.18));padding:10px 14px 24px;display:flex;flex-direction:column;gap:10px}',
'[data-ma-x=dhead]{display:flex;align-items:center;gap:8px;position:sticky;top:0;background:var(--dsw-alias-bg-base,inherit);padding:2px 0 8px;z-index:1}',
'[data-ma-x=block]{display:flex;flex-direction:column;gap:4px}',
'[data-ma-x=blockH]{display:flex;align-items:center;gap:8px;font-size:10px;letter-spacing:.04em;color:var(--dsw-alias-label-tertiary,#9aa0a6)}',
'[data-ma-x=valFull]{font-size:14px;line-height:1.55;white-space:pre-wrap;word-break:break-word;padding:8px 10px;border-radius:7px;background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.10))}',
'[data-ma-x=grid]{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:5px 10px}',
'[data-ma-x=gk]{font-size:10px;color:var(--dsw-alias-label-tertiary,#9aa0a6)}',
'[data-ma-x=gv]{font-size:11px;word-break:break-all}',
'[data-ma-x=ver]{display:flex;flex-direction:column;gap:2px;padding:6px 8px;border-radius:7px;background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.07))}',
'[data-ma-x=vmeta]{font-size:10px;color:var(--dsw-alias-label-tertiary,#9aa0a6)}',
'[data-ma-x=vchg]{font-size:11px;line-height:16px;word-break:break-word}',
'[data-ma-x=ft]{flex:none;display:flex;align-items:center;gap:8px;padding:6px 16px;border-top:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.12))}',
'[data-ma-x=empty]{padding:40px 16px;text-align:center;color:var(--dsw-alias-label-tertiary,#9aa0a6);font-size:11px}',
'[data-ma-x=state]{display:grid;justify-items:start;gap:8px;padding:18px 14px;line-height:1.6;min-width:0}',
'[data-ma-x=state] strong{font-size:13px;font-weight:600}',
'[data-ma-x=state] p{margin:0;color:var(--dsw-alias-label-secondary,#888);overflow-wrap:anywhere}',
'[data-ma-x=stateLines]{display:grid;gap:8px;width:min(100%,360px)}',
'[data-ma-x=stateLines] span{height:7px;border-radius:4px;background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.15))}',
'[data-ma-x=stateLines] span:last-child{width:68%}',
'[data-ma-x=listNotice]{padding:4px 16px;color:var(--dsw-alias-label-secondary,#888);font-size:11px}',
'[data-ma-x=filterSearch]{display:flex;align-items:center;gap:6px;flex:1 1 215px;min-width:0}',
'[data-ma-x=filterSearch] input{min-width:0;width:100%}',
'[data-ma-x=sectionTitle]{font-size:16px;line-height:1.45;font-weight:600}',
'[data-ma-x=previewForm],[data-ma-x=preview],[data-ma-x=disclosureBody]{display:grid;gap:9px;min-width:0}',
'[data-ma-x=previewForm]{padding:16px;border:1px solid var(--ma-edge);border-radius:10px;background:var(--dsw-alias-bg-layer-1,transparent)}',
'dialog[data-ma-save-dialog]{box-sizing:border-box;width:min(480px,calc(100vw - 32px));max-height:calc(100dvh - 32px);padding:0;border:1px solid var(--dsw-alias-border-secondary,GrayText);border-radius:10px;background:var(--dsw-alias-bg-layer-1,Canvas);color:var(--dsw-alias-label-primary,CanvasText)}',
'dialog[data-ma-save-dialog]::backdrop{background:rgba(0,0,0,.5)}',
'[data-ma-save-dialog] label,[data-ma-x=previewForm] > label{display:grid;gap:5px}',
'[data-ma-save-dialog] textarea{min-height:88px;resize:vertical}',
'[data-ma-x=previewInput],[data-ma-x=previewActions]{display:flex;align-items:center;gap:8px;flex-wrap:wrap}',
'[data-ma-x=previewInput] input{min-width:0;min-height:36px}',
'[data-ma-x=previewInput] button{min-height:36px;white-space:nowrap}',
'[data-ma-x=previewOptions]{display:flex;gap:10px;flex-wrap:wrap;padding:8px 0}',
'[data-ma-x=previewOptions] label{display:grid;gap:4px;min-width:142px;font-size:11px}',
'[data-ma-x=disclosure]{min-width:0;border-top:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.18))}',
'[data-ma-x=disclosure]>summary{cursor:pointer;padding:9px 2px;font-size:12px;font-weight:500}',
'[data-ma-x=disclosureBody]{padding:0 0 7px}',
'[data-ma-x=preview]{padding:16px 16px 4px;border:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.25));border-radius:10px;background:var(--dsw-alias-bg-layer-1,rgba(128,128,128,.05))}',
'[data-ma-x=previewHead]{display:flex;align-items:flex-start;justify-content:space-between;gap:12px}',
'[data-ma-x=previewHead]>div{min-width:0}',
'[data-ma-x=previewQuery]{margin:0;font-size:13px;line-height:1.5;color:var(--ma-muted);overflow-wrap:anywhere}',
'[data-ma-x=previewText]{margin:0;max-height:360px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;font-size:12px;line-height:1.75;padding:8px 10px;border-left:2px solid var(--dsw-alias-brand-primary,#3b82f6);background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.10))}',
'[data-ma-x=previewHit]{padding:7px 0;border-bottom:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.18));overflow-wrap:anywhere}',
'[data-ma-x=previewHit] p{margin:4px 0;line-height:1.6}',
'[data-ma-x=historyRow]{display:flex;align-items:baseline;justify-content:space-between;gap:8px;text-align:left;min-width:0;overflow-wrap:anywhere;border:0;border-bottom:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.18));padding:7px 2px;background:transparent;color:inherit;font:inherit}',
'button[data-ma-x=historyRow]:not(:disabled){cursor:pointer}',
'button[data-ma-x=historyRow]:hover:not(:disabled){background:var(--dsw-alias-interactive-bg-hover,rgba(128,128,128,.10))}',
'[data-ma-x=testQuery]{flex:1;min-width:0;padding:0;border:0;background:transparent;color:inherit;text-align:left;font:inherit;overflow-wrap:anywhere}',
'[data-ma-x=testQuery]:not(:disabled){cursor:pointer;text-decoration:underline;text-underline-offset:2px}',
'[data-ma-x=inlineError]{color:var(--dsw-alias-state-error-primary,#e24b4a);line-height:1.5;overflow-wrap:anywhere}',
'[data-ma-x=previewForm] [role=status]:empty{display:none}',
'[data-ma-x=root] :is(button,input,select,summary,[tabindex]):focus-visible{outline:2px solid var(--dsw-alias-brand-primary,#3b82f6);outline-offset:2px}',
'@container (max-width:620px){[data-ma-x=body][data-has-detail]>[data-ma-x=list]{display:none}[data-ma-x=body][data-has-detail]>[data-ma-x=detail]{flex:1;width:auto;max-width:none;min-width:0;border-left:0}[data-ma-x=badges]{margin-left:0}[data-ma-x=previewInput] input{flex-basis:100%}[data-ma-x=previewInput] button{align-self:flex-start}[data-ma-x=historyRow]{flex-wrap:wrap}}',
'[data-ma-x=scroll]{flex:1;min-height:0;overflow:auto;scroll-padding:12px;padding:14px 16px 24px;display:flex;flex-direction:column;gap:14px}',
'[data-ma-x=metrics]{display:flex;gap:14px;flex-wrap:wrap;padding:10px 12px;border-radius:8px;background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.08))}',
'[data-ma-x=metric]{display:flex;flex-direction:column;gap:1px;min-width:56px}',
'[data-ma-x=mval]{font-size:16px;font-weight:500}',
'[data-ma-x=mcap]{font-size:10px;color:var(--dsw-alias-label-tertiary,#9aa0a6)}',
'[data-ma-x=hits]{display:flex;flex-direction:column;gap:4px}',
'[data-ma-x=pre]{margin:0;max-height:240px;overflow:auto;white-space:pre-wrap;word-break:break-word;font-size:11px;line-height:17px;font-family:var(--font-mono,monospace);padding:9px 11px;border-radius:7px;background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.10));color:var(--dsw-alias-label-secondary,#999)}',
'[data-ma-x=prog]{height:5px;border-radius:3px;background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.18));overflow:hidden}',
'[data-ma-x=prog] > span{display:block;height:100%;background:var(--dsw-alias-brand-primary,#3b82f6);transition:width .2s}',
'[data-ma-x=brow]{padding:7px 9px;border-radius:7px;font-size:13px;line-height:1.5;overflow-wrap:anywhere;background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.05))}',
'[data-ma-x=brow][data-ok=no]{background:rgba(226,75,74,.09)}',
'[data-ma-x=mono]{font-family:var(--font-mono,monospace)}',
'[data-ma-x=tokScroll]{flex:1;min-height:0;overflow:auto;padding:14px 16px 28px;display:flex;flex-direction:column;gap:14px}',
'[data-ma-x=tokHead]{display:flex;align-items:center;gap:10px;flex-wrap:wrap}',
'[data-ma-x=tokHead] [data-ma-x=meta]{margin-left:auto}',
'[data-ma-x=tokTitle]{font-size:14px;font-weight:650;letter-spacing:.01em}',
'[data-ma-x=tokSub]{font-size:10px;color:var(--dsw-alias-label-tertiary,#9aa0a6);margin-top:1px}',
'[data-ma-x=tokSleep]{display:inline-flex;align-items:center;gap:4px;padding:1px 7px;border-radius:999px;font-size:10px;line-height:16px;white-space:nowrap;color:var(--dsw-alias-label-secondary,#888);background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.10))}',
'[data-ma-x=tokSleep][data-busy]{color:var(--ma-warn);background:rgba(217,119,6,.12)}',
'[data-ma-x=tokHero]{display:grid;grid-template-columns:minmax(240px,.9fr) minmax(0,1.6fr);gap:10px;align-items:stretch}',
'[data-ma-x=tokHeroMain]{position:relative;overflow:hidden;padding:14px 16px 13px;border-radius:12px;background:var(--dsw-alias-bg-layer-1,transparent);border:1px solid var(--ma-edge);animation:tokCardIn .5s cubic-bezier(.2,.8,.2,1) both}',
'[data-ma-x=tokHeroK]{font-size:10px;letter-spacing:.06em;color:var(--dsw-alias-label-secondary,#9aa0a6);position:relative;z-index:1}',
'[data-ma-x=tokHeroV]{margin-top:3px;font-size:30px;line-height:36px;font-weight:650;letter-spacing:-.02em;font-variant-numeric:tabular-nums;position:relative;z-index:1}',
'[data-ma-x=tokHeroV] small{font-size:12px;font-weight:500;letter-spacing:0;color:var(--dsw-alias-label-tertiary,#9aa0a6);margin-left:3px}',
'[data-ma-x=tokHeroSub]{margin-top:2px;font-size:10px;color:var(--dsw-alias-label-tertiary,#9aa0a6);position:relative;z-index:1}',
'[data-ma-x=tokSplit]{display:flex;height:6px;margin-top:10px;border-radius:999px;overflow:hidden;background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.12));position:relative;z-index:1}',
'[data-ma-x=tokSplitIn]{height:100%;background:linear-gradient(90deg,#2dd4bf,#14b8a6);transition:width .7s cubic-bezier(.2,.8,.2,1)}',
'[data-ma-x=tokSplitOut]{height:100%;background:linear-gradient(90deg,#8b5cf6,#6366f1);transition:width .7s cubic-bezier(.2,.8,.2,1)}',
'[data-ma-x=tokHeroFoot]{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:8px;font-size:11px;color:var(--dsw-alias-label-tertiary,#9aa0a6);position:relative;z-index:1}',
'[data-ma-x=tokDot]{width:7px;height:7px;border-radius:2px;flex:none}',
'[data-ma-x=tokCards]{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}',
'[data-ma-x=tokCard]{position:relative;overflow:hidden;padding:10px 12px;border-radius:10px;background:linear-gradient(160deg,var(--dsw-alias-bg-layer-2,rgba(128,128,128,.10)),transparent 70%);border:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.15));min-width:0;animation:tokCardIn .5s cubic-bezier(.2,.8,.2,1) both;transition:transform .18s ease,border-color .18s ease,background .18s ease}',
'[data-ma-x=tokCard]:hover{transform:translateY(-1px);border-color:rgba(148,163,184,.36);background:linear-gradient(160deg,rgba(128,128,128,.14),transparent 70%)}',
'[data-ma-x=tokCard]:before{content:"";position:absolute;left:0;top:0;bottom:0;width:2px;background:var(--tok-accent,#3b82f6);opacity:.95}',
'[data-ma-x=tokCardK]{font-size:10px;color:var(--dsw-alias-label-tertiary,#9aa0a6)}',
'[data-ma-x=tokCardV]{font-size:21px;line-height:27px;font-weight:650;font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:1px}',
'[data-ma-x=tokCardN]{font-size:11px;line-height:14px;color:var(--dsw-alias-label-tertiary,#9aa0a6);margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}',
'[data-ma-x=tokCharts]{display:grid;grid-template-columns:minmax(280px,.95fr) minmax(320px,1.35fr);gap:10px}',
'[data-ma-x=tokLower]{display:grid;grid-template-columns:minmax(250px,.8fr) minmax(360px,1.5fr);gap:10px;align-items:stretch}',
'[data-ma-x=tokPanel]{position:relative;padding:12px 14px;border-radius:12px;background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.06));border:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.14));min-width:0;animation:tokCardIn .5s cubic-bezier(.2,.8,.2,1) both}',
'[data-ma-x=tokPanelH]{display:flex;align-items:baseline;gap:7px;font-size:11px;font-weight:600;color:var(--dsw-alias-label-secondary,#a3a3a3);margin-bottom:9px}',
'[data-ma-x=tokPanelH] em{margin-left:auto;font-style:normal;font-size:11px;font-weight:400;color:var(--dsw-alias-label-tertiary,#9aa0a6);font-variant-numeric:tabular-nums}',
'[data-ma-x=tokPieRow]{display:flex;align-items:center;gap:16px;flex-wrap:wrap}',
'[data-ma-x=tokPieWrap]{position:relative;width:154px;height:154px;flex:none;animation:tokPieIn .8s cubic-bezier(.2,.8,.2,1) both}',
'[data-ma-x=tokPieWrap] svg{filter:drop-shadow(0 5px 16px rgba(45,212,191,.10))}',
'[data-ma-x=tokPieIn]{transform-origin:70px 70px}',
'[data-ma-x=tokPieCenter]{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;pointer-events:none}',
'[data-ma-x=tokPieNum]{font-size:20px;font-weight:650;line-height:25px;white-space:nowrap;font-variant-numeric:tabular-nums}',
'[data-ma-x=tokPieCap]{font-size:11px;color:var(--dsw-alias-label-tertiary,#9aa0a6);margin-top:1px}',
'[data-ma-x=tokLegend]{display:flex;flex-direction:column;gap:3px;min-width:190px;flex:1}',
'[data-ma-x=tokLegendRow]{display:flex;align-items:center;gap:7px;font-size:10px;line-height:16px;min-width:0;padding:3px 5px;border-radius:6px;animation:tokRowIn .4s ease both;transition:background .15s ease}',
'[data-ma-x=tokLegendRow]:hover{background:var(--dsw-alias-interactive-bg-hover,rgba(128,128,128,.10))}',
'[data-ma-x=tokLegendName]{flex:0 0 62px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--dsw-alias-label-secondary,#999)}',
'[data-ma-x=tokLegendBar]{flex:1;height:3px;min-width:26px;border-radius:2px;background:var(--dsw-alias-bg-layer-1,rgba(128,128,128,.12));overflow:hidden}',
'[data-ma-x=tokLegendBar] span{display:block;height:100%;border-radius:2px;transform-origin:left;animation:tokGrowX .8s cubic-bezier(.2,.8,.2,1) both}',
'[data-ma-x=tokLegendVal]{width:48px;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}',
'[data-ma-x=tokLegendPct]{width:38px;text-align:right;color:var(--dsw-alias-label-tertiary,#9aa0a6);font-variant-numeric:tabular-nums}',
'[data-ma-x=tokBars]{position:relative;display:flex;align-items:flex-end;gap:4px;height:176px;padding:2px 0 0;overflow-x:auto;background:repeating-linear-gradient(to top,transparent 0,transparent 34px,rgba(128,128,128,.07) 34px,rgba(128,128,128,.07) 35px)}',
'[data-ma-x=tokBarCol]{flex:1 0 9px;min-width:9px;height:100%;display:flex;flex-direction:column;gap:3px;animation:tokRowIn .35s ease both}',
'[data-ma-x=tokBarTrack]{flex:1;display:flex;flex-direction:column-reverse;justify-content:flex-start;min-height:0;border-radius:4px;background:var(--dsw-alias-bg-layer-1,rgba(128,128,128,.07));overflow:hidden}',
'[data-ma-x=tokBarSeg]{width:100%;flex:none;min-height:0;transform-origin:bottom;animation:tokBarGrow .7s cubic-bezier(.2,.8,.2,1) both}',
'[data-ma-x=tokBarLabel]{font-size:10px;line-height:12px;height:12px;text-align:center;white-space:nowrap;color:var(--dsw-alias-label-tertiary,#9aa0a6);overflow:hidden}',
'[data-ma-x=tokModules]{display:flex;flex-direction:column;gap:9px;padding-top:2px}',
'[data-ma-x=tokModule]{display:grid;grid-template-columns:72px minmax(0,1fr) 94px;gap:8px;align-items:center;font-size:10px;animation:tokRowIn .4s ease both}',
'[data-ma-x=tokModuleName]{display:flex;align-items:center;gap:6px;color:var(--dsw-alias-label-secondary,#999);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}',
'[data-ma-x=tokModuleBar]{height:6px;border-radius:3px;background:var(--dsw-alias-bg-layer-1,rgba(128,128,128,.12));overflow:hidden}',
'[data-ma-x=tokModuleBar] span{display:block;height:100%;border-radius:3px;transform-origin:left;animation:tokGrowX .85s cubic-bezier(.2,.8,.2,1) both}',
'[data-ma-x=tokModuleV]{text-align:right;color:var(--dsw-alias-label-tertiary,#9aa0a6);font-variant-numeric:tabular-nums;white-space:nowrap}',
'[data-ma-x=tokModuleV] b{font-weight:600;color:var(--dsw-alias-label-secondary,#bbb);margin-right:4px}',
'[data-ma-x=tokRecent]{display:flex;flex-direction:column;gap:2px;min-width:0;overflow-x:auto}',
'[data-ma-x=tokRHead],[data-ma-x=tokRow]{display:grid;grid-template-columns:86px 76px minmax(90px,1fr) minmax(70px,1fr) 72px;gap:6px;align-items:center;font-size:10px;line-height:15px;min-width:0}',
'[data-ma-x=tokRHead]{color:var(--dsw-alias-label-tertiary,#9aa0a6);padding:0 2px 4px;border-bottom:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.14));position:sticky;top:0;background:var(--dsw-alias-bg-base,Canvas);backdrop-filter:blur(6px);z-index:1}',
'[data-ma-x=tokRow]{padding:5px 2px;border-bottom:1px solid var(--dsw-alias-border-l2,rgba(128,128,128,.07));white-space:nowrap;overflow:hidden;animation:tokRowIn .35s ease both;transition:background .15s ease}',
'[data-ma-x=tokRow]:hover{background:var(--dsw-alias-interactive-bg-hover,rgba(128,128,128,.10))}',
'[data-ma-x=tokRow] > span{overflow:hidden;text-overflow:ellipsis}',
'[data-ma-x=tokRow] [data-ma-x=tokNumCell]{text-align:right;font-weight:600;font-variant-numeric:tabular-nums;color:var(--dsw-alias-label-primary,inherit)}',
'[data-ma-x=tokChip]{display:inline-flex;align-items:center;gap:4px;max-width:100%;padding:1px 6px;border-radius:999px;font-size:11px;line-height:15px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}',
'[data-ma-x=tokEmpty]{font-size:11px;line-height:18px;color:var(--dsw-alias-label-tertiary,#9aa0a6);padding:10px 2px}',
'[data-ma-x=tokSkeleton]{height:8px;border-radius:4px;background:linear-gradient(90deg,rgba(128,128,128,.08),rgba(128,128,128,.18),rgba(128,128,128,.08));background-size:200% 100%;animation:tokShimmer 1.2s linear infinite}',
'@keyframes tokCardIn{from{opacity:0;transform:translateY(7px)}to{opacity:1;transform:none}}',
'@keyframes tokPieIn{from{opacity:0;transform:rotate(-16deg) scale(.9)}to{opacity:1;transform:none}}',
'@keyframes tokBarGrow{from{transform:scaleY(0)}to{transform:scaleY(1)}}',
'@keyframes tokGrowX{from{transform:scaleX(0)}to{transform:scaleX(1)}}',
'@keyframes tokRowIn{from{opacity:0;transform:translateX(-4px)}to{opacity:1;transform:none}}',
'@keyframes tokShimmer{from{background-position:200% 0}to{background-position:-200% 0}}',
'@container (max-width:760px){[data-ma-x=tokHero],[data-ma-x=tokCharts],[data-ma-x=tokLower]{grid-template-columns:1fr}[data-ma-x=tokCards]{grid-template-columns:repeat(3,minmax(0,1fr))}[data-ma-x=tokRHead],[data-ma-x=tokRow]{grid-template-columns:78px 66px minmax(84px,1fr) minmax(62px,1fr) 62px;font-size:9px}}',
'@media (prefers-reduced-motion:reduce){[data-ma-x^=tok],[data-ma-x^=tok] *{animation:none!important;transition:none!important}}',
    ].join('\n')

    const WORKFLOW_CSS = `
[data-ma-x=scroll]>*,[data-ma-x=tokScroll]>*{box-sizing:border-box;width:100%;max-width:980px;margin-inline:auto;flex-shrink:0}
[data-ma-x=categories]{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
[data-ma-x=categories] select,[data-ma-x=statusSelect]{width:auto;max-width:100%}
[data-ma-x=notice]{display:flex;gap:8px 12px;align-items:center;justify-content:space-between;flex-wrap:wrap;
  padding:9px 12px;line-height:1.55;border-radius:7px;font-size:13px;background:var(--dsw-alias-bg-layer-2,rgba(128,128,128,.12))}
[data-ma-x=notice][data-tone=warn]{color:var(--ma-warn);background:rgba(217,119,6,.11)}
[data-ma-x=panel]>[data-ma-x=notice]{margin:8px 16px 0}
[data-ma-x=compare]{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin:4px 0}
[data-ma-x=compare] strong{display:block;font-size:12px;color:var(--ma-muted);margin-bottom:4px}
[data-ma-summary-metrics]{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:0;margin:2px 0;padding:0;overflow:hidden}
[data-ma-summary-metrics] [data-ma-x=metric]{padding:9px 12px;min-width:0}
[data-ma-summary-metrics] [data-ma-x=metric]+[data-ma-x=metric]{border-left:1px solid var(--ma-edge)}
[data-ma-summary-metrics] [data-final]{background:var(--dsw-alias-interactive-bg-active,rgba(128,128,128,.15))}
[data-ma-summary-metrics] dt{font-size:12px;color:var(--ma-muted)}
[data-ma-summary-metrics] dd{margin:0;font-size:19px;line-height:1.35;font-variant-numeric:tabular-nums}
[data-ma-x=injectedList]{margin:0;padding:0 0 0 24px;font-size:14px;line-height:1.6;color:var(--ma-text);overflow-wrap:anywhere}
[data-ma-x=injectedList] li{padding:5px 0;white-space:pre-wrap}
[data-ma-x=brow]>summary{cursor:pointer}
[data-ma-x=browBody]{padding:8px 0 2px;display:grid;justify-items:start;gap:6px}
[data-ma-x=root] :is(button,input,select,summary,[tabindex]):focus-visible{outline-color:var(--ma-focus)}
[data-ma-x=tokCards]{grid-template-columns:repeat(auto-fit,minmax(min(145px,100%),1fr))}
[data-ma-x=tokCardN]{white-space:normal}
@container(max-width:550px){
  [data-ma-x=bar]>[data-ma-x=filterSearch]{flex-basis:100%}
  [data-ma-x=compare]{grid-template-columns:minmax(0,1fr)}
  [data-ma-x=previewInput] button{flex:1}
}
@media(prefers-reduced-motion:reduce){
  [data-ma-sw],[data-ma-knob],[data-ma-x=prog]>span{transition:none}
}
`

    /* ── 小组件 ── */

    function Toggle({ on, onChange, disabled, title }) {
      return h('button', {
        'data-ma-sw': '', role: 'switch', 'aria-checked': !!on, 'aria-label': title, 'data-on': on ? '' : undefined, title,
        disabled: disabled || undefined,
        onClick: () => !disabled && onChange(!on),
        type: 'button',
      }, h('span', { 'data-ma-knob': '' }))
    }

    function Field({ label, note, children }) {
      return h('label', { 'data-ma-sec': '', style: { gap: '4px' } },
        h('span', { 'data-ma-label': '' }, label),
        children,
        note ? h('span', { 'data-ma-note': '' }, note) : null,
      )
    }

    /* ── 记忆浏览器 ── */

    function MBadge(props) {
      // 带 onClick 的徽章就是一个快捷入口（顶部「冲突 / 探针 / VCS」点了直接切分类），
      // 没有 onClick 的仍然是纯展示，避免整行徽章都被误认为可点。
      const clickable = typeof props.onClick === 'function'
      return h('span', {
        'data-ma-badge': '', 'data-tone': props.tone || '', title: props.title,
        'data-click': clickable ? '' : undefined,
        role: clickable ? 'button' : undefined,
        tabIndex: clickable ? 0 : undefined,
        onClick: clickable ? props.onClick : undefined,
        onKeyDown: clickable ? (e) => {
          if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); props.onClick() }
        } : undefined,
      }, props.children)
    }

    function MSeg(props) {
      return h('div', { 'data-ma-seg': '', role: props.label ? 'group' : undefined, 'aria-label': props.label }, (props.options || []).map((o) => h('button', {
        key: o.value, type: 'button', 'data-on': props.value === o.value ? '' : undefined,
        'aria-pressed': props.value === o.value,
        onClick: () => props.onChange(o.value),
      }, o.label)))
    }

    function LoadingState({ label }) {
      return h('div', { 'data-ma-x': 'state', role: 'status' },
        h('strong', null, label),
        h('div', { 'data-ma-x': 'stateLines', 'aria-hidden': true }, h('span'), h('span')))
    }

    function EmptyState({ title, description, children }) {
      return h('div', { 'data-ma-x': 'state' },
        h('strong', null, title),
        description ? h('p', null, description) : null,
        children)
    }

    function fmtBytes(n) {
      if (!n) return '—'
      return n > 1073741824 ? (n / 1073741824).toFixed(2) + ' GB' : (n / 1048576).toFixed(1) + ' MB'
    }
    function fmtTime(s) { return s ? new Date(s).toLocaleString() : '—' }

    /**
     * 维护任务「上次跳过」的原因 -> 给人看的一句话。
     * 后端只记机器可读的 reason（unchanged-content / busy / ...），翻译放前端，
     * 这样面板文案改动不需要动 schedule-state.json。
     */
    function skipReasonText(reason) {
      return ({
        'unchanged-content': '内容无变化',
        busy: '另一个维护任务在运行',
        'revision-unavailable': '读不到内容修订',
        'no-baseline': '首次运行',
        'content-changed': '内容有变化',
        manual: '手动触发',
      })[reason] || String(reason || '未知原因')
    }

    function cut(s, n) {
      s = String(s == null ? '' : s)
      return s.length > n ? s.slice(0, n) + '…' : s
    }


    /* ── Token 消耗面板 ── */

    const TOKEN_RANGES = [
      { value: '24h', label: '24 小时' },
      { value: '7d', label: '7 天' },
      { value: '30d', label: '30 天' },
      { value: 'all', label: '全部' },
    ]

    // 颜色只认 category key：新增类别会自动落到灰色，不会串色。
    const TOKEN_COLORS = {
      probe: '#a855f7',
      consolidation: '#3b82f6',
      encoding: '#22c55e',
      maintenance: '#f59e0b',
      retrieval: '#14b8a6',
      forgetting: '#ef4444',
      chat: '#64748b',
      other: '#94a3b8',
    }

    const TOKEN_GROUP_COLORS = {
      probe: '#a855f7',
      memory: '#3b82f6',
      other: '#64748b',
    }

    function fmtTokens(value) {
      const n = Number(value) || 0
      const cut = (v) => String(Number(v.toFixed(1))).replace(/\.0$/, '')
      if (n >= 1e9) return cut(n / 1e9) + 'B'
      if (n >= 1e6) return cut(n / 1e6) + 'M'
      if (n >= 1e3) return cut(n / 1e3) + 'K'
      return String(Math.round(n))
    }

    function fmtExact(value) { return (Number(value) || 0).toLocaleString() }

    /** 数字滚动：从上一个值缓动到新值；减少动态偏好时直接落终值。 */

    function TokenPie(props) {
      const categories = (props.categories || []).filter((c) => (Number(c.total) || 0) > 0)
      const total = Number(props.total) || 0
      const shown = Number(props.displayTotal) || total
      const R = 54
      const C = 2 * Math.PI * R
      let offset = 0
      const segments = categories.map((c) => {
        const dash = total > 0 ? (Number(c.total) / total) * C : 0
        const node = h('circle', {
          key: c.key, cx: 70, cy: 70, r: R, fill: 'none',
          stroke: TOKEN_COLORS[c.key] || '#94a3b8', strokeWidth: 15,
          strokeDasharray: dash + ' ' + Math.max(0, C - dash),
          strokeDashoffset: -offset, transform: 'rotate(-90 70 70)',
          style: { transition: 'stroke-dasharray .8s cubic-bezier(.2,.8,.2,1), stroke-dashoffset .8s cubic-bezier(.2,.8,.2,1)' },
        })
        offset += dash
        return node
      })
      return h('div', { 'data-ma-x': 'tokPieWrap' },
        h('svg', { width: 154, height: 154, viewBox: '0 0 140 140', 'aria-hidden': 'true' },
          h('circle', {
            cx: 70, cy: 70, r: R, fill: 'none', strokeWidth: 15,
            stroke: 'var(--dsw-alias-bg-layer-2,rgba(128,128,128,.14))',
          }),
          h('g', { 'data-ma-x': 'tokPieIn' }, segments),
        ),
        h('div', { 'data-ma-x': 'tokPieCenter' },
          h('div', { 'data-ma-x': 'tokPieNum' }, fmtTokens(shown)),
          h('div', { 'data-ma-x': 'tokPieCap' }, '总 Token'),
        ),
      )
    }

    function TokenBars(props) {
      const series = props.series || []
      const max = Math.max(1, ...series.map((s) => Number(s.total) || 0))
      const labelEvery = Math.max(1, Math.ceil(series.length / 8))
      return h('div', { 'data-ma-x': 'tokBars' }, series.map((s, i) => {
        const parts = [
          ['probe', Number(s.probe) || 0],
          ['memory', Number(s.memory) || 0],
          ['other', Number(s.other) || 0],
        ].filter(([, v]) => v > 0)
        return h('div', {
          key: s.key, 'data-ma-x': 'tokBarCol',
          style: { animationDelay: (i * 18) + 'ms' },
          title: s.label + '：' + fmtExact(s.total) + ' Token',
        },
          h('div', { 'data-ma-x': 'tokBarTrack' },
            parts.length
              ? parts.map(([key, v], j) => h('div', {
                key, 'data-ma-x': 'tokBarSeg',
                style: {
                  height: ((v / max) * 100).toFixed(2) + '%',
                  background: TOKEN_GROUP_COLORS[key],
                  animationDelay: (i * 18 + j * 40) + 'ms',
                },
              }))
              : h('div', { 'data-ma-x': 'tokBarSeg', style: { height: '2px', background: 'rgba(148,163,184,.28)' } }),
          ),
          h('div', { 'data-ma-x': 'tokBarLabel' },
            (i % labelEvery === 0 || i === series.length - 1) ? s.label : ''),
        )
      }))
    }

    function TokenModules(props) {
      const total = Number(props.total) || 0
      const groups = props.groups || {}
      const rows = [
        ['memory', '维护记忆', groups.memory || {}, TOKEN_GROUP_COLORS.memory],
        ['probe', '探针分析', groups.probe || {}, TOKEN_GROUP_COLORS.probe],
        ['other', '其他', groups.other || {}, TOKEN_GROUP_COLORS.other],
      ]
      return h('div', { 'data-ma-x': 'tokModules' }, rows.map(([key, label, row, color], i) => {
        const value = Number(row.total) || 0
        const pct = total > 0 ? (value / total) * 100 : 0
        return h('div', { key, 'data-ma-x': 'tokModule', style: { animationDelay: (i * 55) + 'ms' } },
          h('span', { 'data-ma-x': 'tokModuleName' },
            h('span', { 'data-ma-x': 'tokDot', style: { background: color } }), label),
          h('div', { 'data-ma-x': 'tokModuleBar' },
            h('span', { style: { width: pct.toFixed(2) + '%', background: color, animationDelay: (i * 55) + 'ms' } })),
          h('span', { 'data-ma-x': 'tokModuleV' },
            h('b', null, fmtTokens(value)), pct.toFixed(1) + '%'),
        )
      }))
    }

    function TokenDashboard({ userId = '' } = {}) {
      const [range, setRange] = useState('7d')
      const [tokenReport, setTokenReport] = useState(null)
      const [busy, setBusy] = useState(false)
      const [err, setErr] = useState(null)
      const seqRef = useRef(0)

      const load = useCallback(async (key) => {
        const seq = ++seqRef.current
        setBusy(true); setErr(null)
        try {
          const d = await callRetry(withUserParam('/memory/tokens?range=' + encodeURIComponent(key), userId))
          if (seq === seqRef.current) setTokenReport({ key, userId, data: d })
        } catch (e) {
          if (seq === seqRef.current) setErr(e)
        } finally {
          if (seq === seqRef.current) setBusy(false)
        }
      }, [userId])

      useEffect(() => { load(range) }, [range, load])

      const data = tokenReport?.key === range && tokenReport?.userId === userId ? tokenReport.data : null
      const totals = (data && data.totals) || { total: 0, prompt: 0, completion: 0, calls: 0, estimated: 0 }
      const groups = (data && data.groups) || {}
      const memory = groups.memory || {}
      const probe = groups.probe || {}
      const other = groups.other || {}
      const cats = (data && data.categories) || []
      const series = (data && data.series) || []
      const recent = (data && data.recent) || []
      // 调度快照随 /memory/tokens 一起返回（同一份 schedule-state.json）。
      // 只在这里展示「下次睡眠」与当前维护任务，不额外发请求。
      const schedule = (data && data.schedule) || null
      const sleepJob = (schedule && schedule.jobs && schedule.jobs.sleep) || {}
      const sleepNext = sleepJob.nextRun || null
      const busyLabel = schedule && schedule.running && schedule.lock
        ? (schedule.lock.label || schedule.lock.kind || '维护任务') : ''
      const generatedAt = (data && data.generatedAt) || ''
      const animKey = range + '|' + generatedAt
      const promptPct = totals.total > 0 ? ((Number(totals.prompt) || 0) / totals.total) * 100 : 0
      const outPct = totals.total > 0 ? ((Number(totals.completion) || 0) / totals.total) * 100 : 0
      const peak = Math.max(0, ...series.map((s) => Number(s.total) || 0))
      const empty = (text) => h('div', { 'data-ma-x': 'tokEmpty' }, text)
      const card = (label, value, note, accent, calls, delay) => h('div', {
        'data-ma-x': 'tokCard', key: label,
        style: { '--tok-accent': accent, animationDelay: delay + 'ms' },
      },
        h('div', { 'data-ma-x': 'tokCardK' }, label),
        h('div', { 'data-ma-x': 'tokCardV' }, value),
        h('div', { 'data-ma-x': 'tokCardN' },
          note + (calls ? ' · ' + fmtExact(calls) + ' 次' : '')),
      )

      const metaText = data && data.range
        ? (data.range.label + ' · ' + data.range.bucketLabel + (generatedAt ? ' · 更新 ' + fmtTime(generatedAt) : ''))
        : ''

      return h('div', { 'data-ma-x': 'tokScroll' }, [
        h('div', { 'data-ma-x': 'tokHead', key: 'head' },
          h('div', { key: 'title' },
            h('div', { 'data-ma-x': 'tokTitle' }, 'Token 用量')),
          h(MSeg, { key: 'seg', value: range, onChange: setRange, options: TOKEN_RANGES }),
          h('span', { 'data-ma-x': 'meta', key: 'meta' }, metaText),
          busyLabel
            ? h('span', { key: 'busy', 'data-ma-x': 'tokSleep', 'data-busy': '', title: '维护锁当前被占用；前台召回走独立通道，不受影响' },
              '维护中：' + busyLabel)
            : null,
          sleepNext
            ? h('span', { key: 'sleep', 'data-ma-x': 'tokSleep', title: '自动睡眠巩固的下一次计划时间（来自 schedule-state.json）' },
              '下次睡眠 ' + fmtTime(sleepNext))
            : null,
          h('button', {
            key: 'refresh', 'data-ma-btn': '', type: 'button', disabled: busy,
            onClick: () => load(range),
          }, busy ? '刷新中…' : '刷新'),
        ),
        err ? h('div', { key: 'err', 'data-ma-x': 'err' },
          h('div', { 'data-ma-x': 'errTop' }, err.message || 'Token 统计加载失败'),
          h('div', { 'data-ma-x': 'errAct' },
            h('button', { 'data-ma-btn': '', type: 'button', onClick: () => load(range) }, '重试')),
        ) : null,
        !data && !err ? h(LoadingState, { key: 'loading', label: '正在读取所选范围的用量' }) : null,
        data ? h(React.Fragment, { key: 'report-' + animKey },
        h('div', { 'data-ma-x': 'tokHero', key: 'hero-' + animKey },
          h('div', { 'data-ma-x': 'tokHeroMain' },
            h('div', { 'data-ma-x': 'tokHeroK' }, '总 Token 用量'),
            h('div', { 'data-ma-x': 'tokHeroV' }, fmtTokens(totals.total), h('small', null, 'tokens')),
            h('div', { 'data-ma-x': 'tokHeroSub' },
              '输入 ' + fmtTokens(totals.prompt) + ' · 输出 ' + fmtTokens(totals.completion)),
            h('div', { 'data-ma-x': 'tokSplit' },
              h('span', { key: 'in', 'data-ma-x': 'tokSplitIn', style: { width: promptPct.toFixed(1) + '%' } }),
              h('span', { key: 'out', 'data-ma-x': 'tokSplitOut', style: { width: outPct.toFixed(1) + '%' } })),
            h('div', { 'data-ma-x': 'tokHeroFoot' },
              h('span', null, '调用 ' + fmtExact(totals.calls) + ' 次'),
              totals.estimated ? h('span', null, ' · 估算 ' + fmtExact(totals.estimated) + ' 次') : null,
              h('span', null, ' · ' + ((data && data.range && data.range.bucketLabel) || '按天'))),
          ),
          h('div', { 'data-ma-x': 'tokCards' }, [
            card('维护记忆', fmtTokens(memory.total), '巩固 · 编码 · 会话记忆 · 维护 · 冲突裁决 · 遗忘', TOKEN_GROUP_COLORS.memory, memory.calls, 60),
            card('探针分析', fmtTokens(probe.total), '分片 LLM 分析与回收', TOKEN_GROUP_COLORS.probe, probe.calls, 110),
            card('其他', fmtTokens(other.total), '检索 · 对话 · 未分类', TOKEN_GROUP_COLORS.other, other.calls, 160),
          ])),
        h('div', { 'data-ma-x': 'tokCharts', key: 'charts-' + animKey },
          h('div', { 'data-ma-x': 'tokPanel', style: { animationDelay: '80ms' } },
            h('div', { 'data-ma-x': 'tokPanelH' }, '按类别', h('em', null, cats.length + ' 类')),
            cats.length && totals.total > 0
              ? h('div', { 'data-ma-x': 'tokPieRow' }, [
                h(TokenPie, { key: 'pie', categories: cats, total: totals.total, displayTotal: totals.total }),
                h('div', { 'data-ma-x': 'tokLegend' }, cats.map((c, i) => {
                  const color = TOKEN_COLORS[c.key] || '#94a3b8'
                  return h('div', {
                    key: c.key, 'data-ma-x': 'tokLegendRow',
                    style: { animationDelay: (i * 35) + 'ms' },
                    title: fmtExact(c.total) + ' Token · ' + fmtExact(c.calls) + ' 次',
                  },
                    h('span', { 'data-ma-x': 'tokDot', style: { background: color } }),
                    h('span', { 'data-ma-x': 'tokLegendName' }, c.label),
                    h('div', { 'data-ma-x': 'tokLegendBar' },
                      h('span', { style: { width: (Number(c.percent) || 0).toFixed(1) + '%', background: color } })),
                    h('span', { 'data-ma-x': 'tokLegendVal' }, fmtTokens(c.total)),
                    h('span', { 'data-ma-x': 'tokLegendPct' }, (Number(c.percent) || 0).toFixed(1) + '%'),
                  )
                })),
              ])
              : empty('还没有 Token 记录。跑一次记忆巩固或探针分析后出现。'),
          ),
          h('div', { 'data-ma-x': 'tokPanel', style: { animationDelay: '120ms' } },
            h('div', { 'data-ma-x': 'tokPanelH' }, '分时间段', h('em', null, '峰值 ' + fmtTokens(peak))),
            totals.total > 0
              ? h(TokenBars, { key: 'bars', series })
              : empty('该时间段暂无记录。'),
          )),
        h('div', { 'data-ma-x': 'tokLower', key: 'lower-' + animKey },
          h('div', { 'data-ma-x': 'tokPanel', style: { animationDelay: '160ms' } },
            h('div', { 'data-ma-x': 'tokPanelH' }, '按模块', h('em', null, 'Token / 占比')),
            totals.total > 0
              ? h(TokenModules, { key: 'modules', groups, total: totals.total })
              : empty('暂无模块分布。'),
          ),
          h('div', { 'data-ma-x': 'tokPanel', style: { animationDelay: '200ms' } },
            h('div', { 'data-ma-x': 'tokPanelH' }, '最近调用', h('em', null, recent.length ? recent.length + ' 条' : '')),
            recent.length
              ? h('div', { 'data-ma-x': 'tokRecent' }, [
                h('div', { 'data-ma-x': 'tokRHead', key: 'h' }, [
                  h('span', { key: 't' }, '时间'), h('span', { key: 'c' }, '类别'),
                  h('span', { key: 'o' }, '操作'), h('span', { key: 'm' }, '模型'),
                  h('span', { key: 'n', style: { textAlign: 'right' } }, 'Token'),
                ]),
                ...recent.map((r, i) => {
                  const color = TOKEN_COLORS[r.category] || '#94a3b8'
                  return h('div', {
                    key: i, 'data-ma-x': 'tokRow',
                    style: { animationDelay: (i * 22) + 'ms' },
                    title: fmtTime(r.at) + ' · ' + fmtExact(r.total) + ' Token',
                  },
                    h('span', { key: 't' }, fmtTime(r.at)),
                    h('span', { key: 'c' },
                      h('span', {
                        'data-ma-x': 'tokChip',
                        style: { color: 'var(--dsw-alias-label-primary,inherit)', background: color + '1c', border: '1px solid ' + color + '33' },
                      }, r.label)),
                    h('span', { key: 'o', title: r.operation || r.channel || '' }, r.operation || r.channel || '—'),
                    h('span', { key: 'm', title: r.model || '' }, r.model || '—'),
                    h('span', { key: 'n', 'data-ma-x': 'tokNumCell' },
                      (r.estimated ? '≈' : '') + fmtExact(r.total)),
                  )
                }),
              ])
              : empty('暂无调用明细。'),
          )),
        ) : null,
      ])
    }

    /**
     * 视图级错误边界：渲染期异常（数据形状变了、字段 undefined 上取属性等）
     * 只毁掉这一块，不让整个会话页白屏；同时给出可恢复按钮和错误原文。
     */
    class ViewBoundary extends React.Component {
      constructor(props) {
        super(props)
        this.state = { error: null }
      }
      static getDerivedStateFromError(error) {
        return { error }
      }
      componentDidCatch(error, info) {
        try { console.error('[dsh-supermemory-plugin] 视图渲染异常', error, info) } catch { /* 控制台不可用就算了 */ }
      }
      render() {
        if (!this.state.error) return this.props.children
        const message = this.state.error?.message || String(this.state.error)
        return h('div', { 'data-ma-x': 'root' },
          h('div', { 'data-ma-x': 'err' },
            h('div', { 'data-ma-x': 'errTop' }, '记忆库页面渲染出错'),
            h('div', { 'data-ma-x': 'errHint' }, message),
            h('div', { 'data-ma-x': 'errHint' }, '数据没有丢。可点「恢复页面」重试；反复出现请把这条错误发我。'),
            h('div', { 'data-ma-x': 'errAct' },
              h('button', {
                'data-ma-btn': '', 'data-primary': '', type: 'button',
                onClick: () => this.setState({ error: null }),
              }, '恢复页面'),
            ),
          ))
      }
    }

    const FACT_STATUS = [
      { value: 'all', label: '全部状态' },
      { value: 'active', label: '生效中' },
      { value: 'archived', label: '已归档' },
      { value: 'superseded', label: '已被替代' },
      { value: 'pending', label: '待确认' },
    ]
    const STATUS_LABEL = {
      active: '生效中', archived: '已归档', superseded: '已被替代',
      pending: '待确认', folded: '已并入摘要', resolved: '已裁决', deleted: '已删除',
    }
    const BROWSE_SEARCH = {
      semantic: '搜索实体或事实内容', episodic: '搜索情景摘要',
      lessons: '搜索失败、原因、修复或教训', procedural: '搜索技能名称或触发词',
    }
    const CONFLICT_ACTIONS = {
      'accept-new': ['采纳新事实', '新事实生效，旧事实标记为已被替代。'],
      'keep-old': ['保留旧事实', '新事实归档，继续使用旧事实。'],
      both: ['让两条同时生效', '两条事实都会参与检索。适合各自描述不同情况的记录。'],
    }

    const statusLabel = (status) => STATUS_LABEL[status] || status || '—'
    const AGENT_CONFLICT_ACTION = ['AI Agent 自动裁决', '先核验本机证据；无法核验时由维护模型逐条判断，低置信度保留待裁决，Token 计入「AI 冲突裁决」。']
    // 所有待裁冲突都同时给「采纳新事实 / 保留旧事实 / 两条同时生效 / AI Agent」。
    // requiresUser 只表达「是否需要用户确认」，不能拿它把人工保留旧事实的入口藏掉。
    const conflictActions = () => [
      ...Object.entries(CONFLICT_ACTIONS),
      ['agent', AGENT_CONFLICT_ACTION],
    ]
    const LIST_PAGE_SIZE = 30

    function MemoryView({ ctx, sessionId } = {}) {
      const [ov, setOv] = useState(null)
      const [kind, setKind] = useState('semantic')
      const [q, setQ] = useState('')
      const [status, setStatus] = useState('all')
      const [list, setList] = useState(null)
      const [listError, setListError] = useState(null)
      const [loadingList, setLoadingList] = useState(true)
      const [offset, setOffset] = useState(0)
      const LIMIT = LIST_PAGE_SIZE
      const [sel, setSel] = useState(null)
      const [busy, setBusy] = useState('')
      const [err, setErr] = useState(null)
      const [diag, setDiag] = useState('')
      const [note, setNote] = useState('')
      const [auto, setAuto] = useState(null)
      const [analysis, setAnalysis] = useState(null)
      const [users, setUsers] = useState([])
      const [userId, setUserId] = useState('')
      const [panel, setPanel] = useState('browse')
      const [visitedLab, setVisitedLab] = useState(false)
      const [embedSettings, setEmbedSettings] = useState(false)
      const [backToPreview, setBackToPreview] = useState(false)
      const [archivedFact, setArchivedFact] = useState(null)
      const restoreScroll = useRef(null)
      const listNode = useRef(null)
      const seqRef = useRef(0)
      const scopeRef = useRef(null)
      const refreshListRef = useRef(null)
      const detailSeq = useRef(0)
      const detailNode = useRef(null)
      const detailTrigger = useRef(null)
      const searchNode = useRef(null)
      const searchable = Boolean(BROWSE_SEARCH[kind])
      const search = searchable ? q.trim() : ''
      const scope = JSON.stringify([kind, search, status, offset, userId])
      const visibleList = list?.scope === scope ? list : null
      const visibleError = listError?.scope === scope ? listError.error : null
      const listPending = loadingList || (!visibleList && !visibleError)
      const items = visibleList?.items || []
      const total = visibleList?.total ?? 0
      const detailOpen = Boolean(sel)
      const selectedFactId = sel?.fact?.id ?? sel?.id

      useEffect(() => {
        if (detailOpen && panel === 'browse') detailNode.current?.focus()
      }, [detailOpen, panel])

      // 记忆库页签占满会话区时把底部对话输入框收起来（切走页签立即恢复）。
      // 只挂一个 documentElement 标记 + 两条作用域 CSS，不读也不改别的插件 DOM。
      useEffect(() => {
        const root = document.documentElement
        root.setAttribute('data-ma-explorer', '')
        return () => root.removeAttribute('data-ma-explorer')
      }, [])

      // 用户列表：顶部「记忆库」下拉一次加载；切换时只换本次请求的 userId。
      useEffect(() => {
        let alive = true
        call('/memory/users').then((d) => {
          if (alive) setUsers(Array.isArray(d?.users) ? d.users : [])
        }).catch(() => { /* 读不到用户列表时仍可浏览当前库 */ })
        return () => { alive = false }
      }, [])

      // 当前页面的记忆库作用域：空 = 跟随插件配置；非空 = 该用户的独立库。
      const mCall = useCallback((path, init) => call(withUserParam(path, userId), init), [userId])
      const mRetry = useCallback((path, init) => callRetry(withUserParam(path, userId), init), [userId])

      const loadOverview = useCallback(async () => {
        try {
          const d = await mRetry('/memory/overview')
          setOv(d.overview)
        } catch (e) {
          // 保留上一次的概览：接口抖动不该把整页清空。
          setErr(e)
        }
      }, [mRetry])

      const retryAll = () => {
        setErr(null); setDiag('')
        loadOverview(); loadList()
      }

      const diagnose = async () => {
        try {
          const d = await call('/memory/health')
          setDiag(JSON.stringify(d, null, 2))
        } catch (e) {
          setDiag('诊断失败：' + (e.message || e) + (e.code ? '（' + e.code + '）' : ''))
        }
      }

      const loadList = useCallback(async () => {
        // The request belongs to the filters used to launch it.
        if (scopeRef.current !== scope) return
        const seq = ++seqRef.current
        setLoadingList(true)
        setListError(null)
        try {
          let its = []
          let tot = 0
          if (kind === 'conflicts') {
            // 默认只看待裁决：已裁决的历史冲突有几十条，全量铺开会把真正要处理的埋掉。
            const cs = status === 'pending' ? 'pending' : 'all'
            const d = await mRetry('/memory/conflicts?status=' + cs + '&limit=100')
            its = d.items || []
            tot = d.total == null ? its.length : d.total
          } else if (kind === 'vcs') {
            const d = await mRetry('/memory/vcs?limit=30')
            its = d.commits || []
            tot = d.totalCommits || 0
          } else if (kind === 'probes') {
            const o = await mRetry('/memory/overview')
            if (seq !== seqRef.current) return
            setOv(o.overview)
            its = o.overview.probes || []
            tot = its.length
          } else {
            const path = kind === 'semantic' ? '/memory/facts'
              : (kind === 'episodic' || kind === 'lessons' ? '/memory/episodes' : '/memory/procedures')
            const p = new URLSearchParams({ limit: String(LIMIT), offset: String(offset) })
            if (search) p.set('q', search)
            if (kind === 'lessons') p.set('lessons', '1')
            if (status !== 'all') p.set('status', status)
            const d = await mRetry(path + '?' + p.toString())
            its = d.items || []
            tot = d.total || 0
          }
          if (seq !== seqRef.current) return
          setList({ scope, items: its, total: tot })
        } catch (e) {
          if (seq !== seqRef.current) return
          // 保留旧列表仅限同一组筛选条件。
          setListError({ scope, error: e })
        } finally {
          if (seq === seqRef.current) setLoadingList(false)
        }
      }, [kind, search, status, offset, scope, mRetry])

      useEffect(() => { loadOverview() }, [loadOverview])
      useEffect(() => {
        scopeRef.current = scope
        refreshListRef.current = loadList
        const timer = setTimeout(loadList, search ? 300 : 0)
        return () => {
          clearTimeout(timer)
          scopeRef.current = null
          refreshListRef.current = null
          seqRef.current++
        }
      }, [loadList, scope, search])

      const closeDetail = (restoreFocus = false) => {
        detailSeq.current++
        setSel(null)
        if (restoreFocus) {
          const trigger = detailTrigger.current
          const scroll = restoreScroll.current
          requestAnimationFrame(() => {
            if (listNode.current && scroll != null) listNode.current.scrollTop = scroll
            if (trigger?.isConnected) trigger.focus({ preventScroll: true })
            else searchNode.current?.focus()
          })
        }
        detailTrigger.current = null
        restoreScroll.current = null
      }

      const changeList = (k, nextStatus, nextOffset, nextQuery) => {
        const nextSearch = BROWSE_SEARCH[k] ? nextQuery.trim() : ''
        if (JSON.stringify([k, nextSearch, nextStatus, nextOffset]) !== scope) {
          scopeRef.current = null
          seqRef.current++
          setLoadingList(true)
          closeDetail()
        }
        setKind(k); setStatus(nextStatus); setOffset(nextOffset); setQ(nextQuery)
      }

      const pickKind = (k) => {
        if (k !== kind) changeList(k, k === 'conflicts' ? 'pending' : 'all', 0, q)
      }
      const jump = (k, st = k === 'conflicts' ? 'pending' : 'all') => {
        setPanel('browse')
        changeList(k, st, 0, '')
      }
      const changeStatus = (st) => changeList(kind, st, 0, q)
      const changePage = (page) => changeList(kind, status, page, q)
      const changeSearch = (text) => changeList(kind, status, text.trim() === search ? offset : 0, text)
      const changeUser = (next) => {
        const value = String(next || '')
        if (value === userId) return
        setUserId(value)
        setOffset(0)
        setList(null); setListError(null); setLoadingList(true)
        setOv(null) // 概览/待裁决数属于旧库，等新库加载完再显示，避免短暂错配
        closeDetail()
      }

      const openFact = async (id, trigger) => {
        if (trigger) {
          detailTrigger.current = trigger
          restoreScroll.current = listNode.current?.scrollTop
        }
        const seq = ++detailSeq.current
        setSel({ mode: 'loading', id })
        try {
          const d = await mRetry('/memory/fact?id=' + encodeURIComponent(id))
          if (seq === detailSeq.current) setSel({ ...d, mode: 'fact' })
        } catch (error) {
          if (seq === detailSeq.current) setSel({ mode: 'error', id, error })
        }
      }

      const openLocalDetail = (mode, item, trigger) => {
        detailSeq.current++
        detailTrigger.current = trigger
        restoreScroll.current = listNode.current?.scrollTop
        setSel({ mode, item })
      }

      const actFact = async (restore, f = sel?.fact) => {
        if (!f || busy) return
        const name = f.entity + ' · ' + f.relation + '（#' + f.id + '）'
        const confirmation = restore
          ? '恢复「' + name + '」为生效状态？它会重新参与检索。'
          : '归档「' + name + '」？归档后停止参与日常检索，正文和版本记录会保留。'
        if (!window.confirm(confirmation)) return
        const detailRequest = detailSeq.current
        setBusy('act')
        try {
          await mCall('/memory/fact/archive', {
            method: 'POST', headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ id: f.id, restore: restore }),
          })
          setNote(restore ? '已恢复事实' : '已归档事实')
          setArchivedFact(restore ? null : f)
          await refreshListRef.current?.()
          await loadOverview()
          if (detailRequest === detailSeq.current && sel?.fact?.id === f.id) await openFact(f.id)
        } catch (e) { setErr(e) }
        finally { setBusy('') }
      }

      const resolveConflict = async (conflict, resolution) => {
        const [action, consequence] = resolution === 'agent' ? AGENT_CONFLICT_ACTION : CONFLICT_ACTIONS[resolution]
        const id = conflict.conflictId
        if (!window.confirm(action + '（冲突 #' + id + '）？\n' + consequence)) return
        setBusy('conf')
        try {
          const result = await mCall('/memory/conflict/resolve', {
            method: 'POST', headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ id: id, resolution: resolution }),
          })
          setNote(result.status === 'pending' ? '仍待核验 · ' + result.evidence
            : '冲突已裁决' + (result.evidence ? ' · ' + result.evidence : ''))
          await refreshListRef.current?.(); await loadOverview()
        } catch (e) { setErr(e) }
        finally { setBusy('') }
      }

      const resolveAllConflicts = async () => {
        if (!total) { setNote('当前没有待裁决冲突'); return }
        if (!window.confirm('AI Agent 将逐条裁决 ' + total + ' 条冲突。\n'
          + '先核验本机路径/探针证据，无法核验时调用维护模型判断；模型不可用、格式坏或置信度不足的条目会保留待裁决。\n'
          + '会消耗 Token（计入「AI 冲突裁决」）。继续？')) return
        setBusy('conflict-all')
        try {
          const result = await mCall('/memory/conflict/resolve-all', { method: 'POST' })
          const parts = ['已裁决 ' + (result.resolved || 0) + ' 条']
          if (result.resolvedByLocal) parts.push('本机证据 ' + result.resolvedByLocal + ' 条')
          if (result.resolvedByLlm) parts.push('AI 判断 ' + result.resolvedByLlm + ' 条')
          if (result.llmCalls) parts.push('模型调用 ' + result.llmCalls + ' 次')
          if (result.deferred) parts.push('保留待裁决 ' + result.deferred + ' 条')
          if (result.pendingAfter && result.pendingAfter !== result.deferred) parts.push('仍待裁决 ' + result.pendingAfter + ' 条')
          if (result.errors) parts.push('异常 ' + result.errors + ' 条')
          setNote('AI Agent 全部裁决：' + parts.join('，'))
          await refreshListRef.current?.(); await loadOverview()
        } catch (e) { setErr(e) }
        finally { setBusy('') }
      }

      const runProbes = async () => {
        setBusy('probes')
        try {
          const d = await mCall('/memory/probes/run', { method: 'POST' })
          const ps = d.probes || []
          setNote('探针跑完：' + ps.filter((p) => p.lastStatus === 'ok').length + '/' + ps.length + ' ok（' + (d.elapsedMs || 0) + ' ms）')
          await refreshListRef.current?.()
        } catch (e) { setErr(e) }
        finally { setBusy('') }
      }

      /** 分析语义记忆 -> 探针候选（dry-run，只预览不写库）。 */
      const analyzeProbes = async () => {
        setBusy('autogen')
        try {
          const d = await mCall('/memory/probes/autogen', {
            method: 'POST', headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ apply: false, limit: 40 }),
          })
          setAuto(d)
          const n = (d.candidates || []).length
          const cov = (d.covered || []).length
          setNote('记忆分析：' + (d.analyzed?.facts || 0) + ' 条 active 事实里找到 ' + n + ' 条可验证断言'
            + (cov ? '（' + cov + ' 条已有同类探针）' : '') + '，确认后登记')
        } catch (e) { setErr(e) }
        finally { setBusy('') }
      }

      /** 把预览中的候选登记成探针（幂等：重跑只更新自动生成的项）。 */
      const applyProbes = async () => {
        const list = (auto && auto.candidates) || []
        if (!list.length) return
        if (!window.confirm('登记 ' + list.length + ' 条探针？已有同类手写探针不会被覆盖。')) return
        setBusy('autogen')
        try {
          const d = await mCall('/memory/probes/autogen', {
            method: 'POST', headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ apply: true, limit: 40 }),
          })
          const s = d.stats || {}
          setAuto(null)
          setNote('探针已登记：新建 ' + (s.created || 0) + ' 条，更新 ' + (s.updated || 0)
            + ' 条' + ((d.covered || []).length ? '，跳过 ' + d.covered.length + ' 条已有项' : ''))
          await refreshListRef.current?.(); await loadOverview()
        } catch (e) { setErr(e) }
        finally { setBusy('') }
      }

      /** 分片分析：每片最多 500 条，LLM 生成候选并登记/回收（后端有 10 分钟桥超时）。 */
      const analyzeShardedProbes = async () => {
        if (!window.confirm('分析新增或改动的环境事实，并登记可用探针？')) return
        setBusy('sharded')
        setAnalysis(null)
        try {
          const d = await mCall('/memory/probes/analyze', {
            method: 'POST', headers: { 'content-type': 'application/json' },
            body: JSON.stringify({
              apply: true, limit: 100, useLlm: true, reconcile: true,
            }),
          })
          setAnalysis(d)
          const a = d.analysis || {}
          setNote('分片分析完成：' + (d.analyzed?.facts || 0) + ' 条事实 / '
            + (d.analyzed?.shards || 0) + ' 片 · 候选 ' + (d.stats?.candidates || 0)
            + ' · 登记 ' + (d.stats?.applied || 0)
            + ' · 复用 ' + (d.analyzed?.reusedFacts || 0) + ' 条'
            + ' · 回收 ' + ((d.reconcile && d.reconcile.archivedCount) || 0)
            + ' · ' + fmtTime(a.finishedAt || d.finishedAt))
          await refreshListRef.current?.(); await loadOverview()
        } catch (e) { setErr(e) }
        finally { setBusy('') }
      }

      /** 只做重复项合并，不跑 LLM；按时间回收由定期分析（带 seen 集合）负责。 */
      const reconcileProbes = async () => {
        if (!window.confirm('合并重复探针？（手写/seed 优先；按时间回收只在定期分析后执行，不会在这里删旧探针）')) return
        setBusy('reconcile')
        try {
          const d = await mCall('/memory/probes/reconcile', {
            method: 'POST', headers: { 'content-type': 'application/json' },
            body: JSON.stringify({}),
          })
          setNote('探针合并完成：合并 ' + (d.mergedGroups || 0) + ' 组，归档 '
            + (d.archivedCount || 0) + ' 条（仅重复项）· ' + fmtTime(d.timestamp))
          await refreshListRef.current?.(); await loadOverview()
        } catch (e) { setErr(e) }
        finally { setBusy('') }
      }

      /** 分片分析结果面板：显示运行时间、分片、LLM 状态和候选来源。 */
      const renderAnalysis = () => {
        if (!analysis || kind !== 'probes') return null
        const a = analysis.analysis || {}
        const list = analysis.candidates || []
        const applied = analysis.applied || []
        const rec = analysis.reconcile || null
        return h('div', { 'data-ma-x': 'autogen' },
          h('div', { 'data-ma-x': 'autogenH' },
            h('span', null, '分片分析 #' + (a.runId == null ? '—' : a.runId)
              + ' · ' + (a.status || '—')
              + ' · ' + (a.factCount == null ? 0 : a.factCount) + ' 条 / '
              + (a.shardCount == null ? 0 : a.shardCount) + ' 片 · LLM ' + (a.llmStatus || '—')),
            h('button', { 'data-ma-btn': '', type: 'button', onClick: () => setAnalysis(null) }, '关闭'),
          ),
          h('div', { 'data-ma-x': 'meta' },
            '开始 ' + fmtTime(a.startedAt || analysis.generatedAt)
            + ' · 结束 ' + fmtTime(a.finishedAt || analysis.finishedAt)
            + ' · 复用 ' + (analysis.analyzed?.reusedFacts || 0) + ' 条'
            + ' · 本轮发送 ' + (analysis.analyzed?.llmFacts || 0) + ' 条'
            + ' · 候选 ' + list.length + ' · 登记 ' + applied.length
            + (rec ? ' · 回收 ' + (rec.archivedCount || 0) : '')),
          (analysis.shards || []).length ? h('div', { 'data-ma-x': 'meta' },
            '分片：' + analysis.shards.map((s) => '#' + s.index + '['
              + (s.factCount || 0) + '条/' + (s.llmStatus || '—') + ']').join(' ')) : null,
          list.length ? list.map((c) => h('div', { 'data-ma-x': 'autogenItem', key: (c.kind || '') + ':' + (c.target || '') + ':' + (c.name || '') },
            h('div', { 'data-ma-x': 'itemTop' },
              h(MBadge, { tone: c.rule === 'llm' ? 'brand' : 'muted' }, c.rule || 'assert'),
              h('span', { 'data-ma-x': 'ent' }, c.name || '—'),
              h(MBadge, { tone: 'muted' }, (c.kind || '') + (c.expect ? ' · ' + c.expect : '')),
            ),
            h('div', { 'data-ma-x': 'meta' }, (c.reason || '')
              + (c.sourceIds && c.sourceIds.length ? ' · 来源 #' + c.sourceIds.join(',') : '')),
          )) : h('div', { 'data-ma-x': 'meta' }, '本轮没有产生新候选。'),
        )
      }

      const renderAutogen = () => {
        if (!auto || kind !== 'probes') return null
        const list = auto.candidates || []
        const covered = auto.covered || []
        return h('div', { 'data-ma-x': 'autogen' },
          h('div', { 'data-ma-x': 'autogenH' },
            h('span', null, '记忆分析：' + list.length + ' 条可验证断言'
              + (auto.analyzed ? '（扫描 ' + auto.analyzed.facts + ' 条 active 事实）' : '')),
            list.length ? h('button', {
              'data-ma-btn': '', 'data-primary': '', type: 'button',
              disabled: !!busy, onClick: applyProbes,
            }, busy === 'autogen' ? '登记中…' : '全部登记') : null,
            h('button', { 'data-ma-btn': '', type: 'button', onClick: () => setAuto(null) }, '关闭'),
          ),
          list.length ? list.map((c) => h('div', { 'data-ma-x': 'autogenItem', key: c.kind + ':' + c.target + ':' + c.name },
            h('div', { 'data-ma-x': 'itemTop' },
              h(MBadge, { tone: 'brand' }, c.rule || 'assert'),
              h('span', { 'data-ma-x': 'ent' }, c.name),
              h(MBadge, { tone: 'muted' }, c.kind + (c.expect ? ' · ' + c.expect : '')),
            ),
            h('div', { 'data-ma-x': 'meta' }, c.reason || ''),
          )) : h('div', { 'data-ma-x': 'meta' }, '没有发现新的可验证断言。'),
          covered.length ? h('div', { 'data-ma-x': 'autogenCovered' },
            '已跳过（同类探针已存在）：'
            + covered.map((c) => c.name + ' → #' + (c.existingId == null ? '—' : c.existingId)).join('；')) : null,
        )
      }

      const copy = async (text) => {
        try { await navigator.clipboard.writeText(String(text || '')); setNote('已复制') }
        catch { setNote('复制失败，请选中文字手动复制。') }
      }

      const changed = (v) => {
        const b = v.before || {}; const a = v.after || {}
        const parts = []
        ;['value', 'status', 'trust', 'entity', 'relation', 'evidence_count'].forEach((k) => {
          if (JSON.stringify(b[k]) !== JSON.stringify(a[k])) {
            parts.push(k + ': ' + cut(b[k], 70) + ' → ' + cut(a[k], 70))
          }
        })
        return parts.length ? parts.join('；') : '（无内容变化）'
      }

      const oc = (ov && ov.conflicts) || {}

      const renderList = () => {
        if (!items.length) {
          if (listPending) return h(LoadingState, { label: search ? '正在搜索记忆' : '正在加载记忆' })
          if (visibleError) return h(EmptyState, { title: '列表未能加载', description: '可以重试当前筛选条件。' })
          if (kind === 'conflicts' && status === 'pending') return h(EmptyState, {
            title: '没有待裁决冲突',
          }, h('button', { 'data-ma-btn': '', type: 'button', onClick: () => changeStatus('all') }, '查看历史裁决'))
          if (search || (searchable && status !== 'all')) return h(EmptyState, {
            title: search ? '没有匹配「' + cut(search, 60) + '」的记录' : '当前状态下没有记录',
            description: '可以换个关键词，或清除筛选条件。',
          }, h('button', { 'data-ma-btn': '', type: 'button',
            onClick: () => {
              changeList(kind, 'all', 0, status === 'all' ? '' : q)
              searchNode.current?.focus()
            } }, status === 'all' ? '清除搜索词' : '清除状态筛选'))
          return h(EmptyState, { title: '这个分类还没有记录' })
        }
        if (kind === 'semantic') {
          return items.map((it) => h('button', {
            key: 'f' + it.id, type: 'button', 'data-ma-x': 'item',
            'data-sel': selectedFactId === it.id ? '' : undefined,
            'aria-current': selectedFactId === it.id ? true : undefined,
            onClick: (event) => openFact(it.id, event.currentTarget),
          },
            h('div', { 'data-ma-x': 'itemTop' },
              h('span', { 'data-ma-x': 'ent' }, [it.entity, it.relation].filter(Boolean).join(' · ') || '—'),
              h(MBadge, { tone: it.status === 'active' ? 'ok' : 'muted' }, statusLabel(it.status)),
            ),
            h('div', { 'data-ma-x': 'val' }, it.value || '—'),
            it.lastVerifiedAt || it.validFrom ? h('div', { 'data-ma-x': 'meta' },
              (it.lastVerifiedAt ? '最近核验 ' : '生效于 ') + fmtTime(it.lastVerifiedAt || it.validFrom)) : null,
          ))
        }
        if (kind === 'episodic' || kind === 'lessons') {
          return items.map((it) => h('button', {
            key: 'e' + it.id, type: 'button', 'data-ma-x': 'item',
            'data-sel': (sel && sel.mode === 'episodic' && sel.item && sel.item.id === it.id) ? '' : undefined,
            onClick: (event) => openLocalDetail('episodic', it, event.currentTarget),
          },
            h('div', { 'data-ma-x': 'itemTop' },
              h('span', { 'data-ma-x': 'id' }, '#' + it.id),
              h(MBadge, { tone: 'muted' }, it.isSummary ? '摘要' : '情景'),
              it.outcome ? h(MBadge, { tone: it.outcome === 'failure' ? 'err' : 'ok' },
                it.outcome === 'failure' ? '失败' : (it.outcome === 'success' ? '成功' : '部分成功')) : null,
              it.lesson ? h(MBadge, { tone: 'brand' }, '有教训') : null,
              h(MBadge, { tone: it.status === 'active' ? 'ok' : 'muted' }, statusLabel(it.status)),
            ),
            h('div', { 'data-ma-x': 'val' }, it.summary || ''),
            h('div', { 'data-ma-x': 'meta' },
              (it.goal ? '目标 ' + cut(it.goal, 40) + ' · ' : '')
              + '重要度 ' + Number(it.importance || 0).toFixed(2)
              + ' · 强度 ' + Number(it.strength || 0).toFixed(2)
              + ' · 访问 ' + (it.accessCount == null ? 0 : it.accessCount)
              + ' · ' + fmtTime(it.createdAt)),
          ))
        }
        if (kind === 'procedural') {
          return items.map((it) => h('button', {
            key: 'p' + it.id, type: 'button', 'data-ma-x': 'item',
            'data-sel': (sel && sel.mode === 'procedure' && sel.item && sel.item.id === it.id) ? '' : undefined,
            onClick: (event) => openLocalDetail('procedure', it, event.currentTarget),
          },
            h('div', { 'data-ma-x': 'itemTop' },
              h('span', { 'data-ma-x': 'id' }, '#' + it.id),
              h('span', { 'data-ma-x': 'ent' }, it.name || '—'),
              h(MBadge, { tone: it.status === 'active' ? 'ok' : 'muted' }, statusLabel(it.status)),
            ),
            h('div', { 'data-ma-x': 'val' }, it.trigger || it.policy || ''),
            h('div', { 'data-ma-x': 'meta' },
              '使用 ' + (it.usageCount == null ? 0 : it.usageCount)
              + ' · 成功率 ' + (it.successRate == null ? '—' : Number(it.successRate).toFixed(2))),
          ))
        }
        if (kind === 'probes') {
          return items.map((p) => h('div', { key: 'pb' + p.id, 'data-ma-x': 'item', style: { cursor: 'default' } },
            h('div', { 'data-ma-x': 'itemTop' },
              h('span', { 'data-ma-x': 'id' }, '#' + p.id),
              h('span', { 'data-ma-x': 'ent' }, p.name || '—'),
              h(MBadge, { tone: p.lastStatus === 'ok' ? 'ok' : 'err' }, p.lastStatus || '未跑'),
              h(MBadge, { tone: 'muted' }, p.kind || '—'),
              p.origin === 'autogen' ? h(MBadge, { tone: 'brand', title: '从记忆自动分析生成' }, '自动') : null,
            ),
            h('div', { 'data-ma-x': 'val' }, p.lastValue || '（没有值）'),
            h('div', { 'data-ma-x': 'meta' }, 'target ' + (p.target || '—')
              + (p.expect ? ' · expect ' + p.expect : '')
              + (p.source ? ' · 来源 #' + p.source : '')
              + ' · 跑 ' + fmtTime(p.lastRun)
              + ' · 建 ' + fmtTime(p.createdAt)
              + ' · 改 ' + fmtTime(p.updatedAt || p.createdAt)
              + (p.lastAnalyzedAt ? ' · 分析 ' + fmtTime(p.lastAnalyzedAt) : '')),
          ))
        }
        if (kind === 'conflicts') {
          return items.map((c) => h('div', { key: 'c' + c.conflictId, 'data-ma-x': 'item', style: { cursor: 'default' } },
            h('div', { 'data-ma-x': 'itemTop' },
              h('span', { 'data-ma-x': 'id' }, '#' + c.conflictId),
              h(MBadge, { tone: c.status === 'pending' ? 'warn' : 'muted' }, c.status === 'pending' ? '待裁决' : statusLabel(c.status)),
              c.resolution ? h(MBadge, { tone: 'brand' }, CONFLICT_ACTIONS[c.resolution]?.[0] || c.resolution) : null,
              h('span', { 'data-ma-x': 'meta' }, '旧 #' + (c.oldId == null ? '—' : c.oldId) + ' ↔ 新 #' + (c.newId == null ? '—' : c.newId)),
            ),
            h('div', { 'data-ma-x': 'compare' },
              h('div', { 'data-ma-x': 'valFull' }, h('strong', null, '原事实'), h('div', null, c.oldText || '—')),
              h('div', { 'data-ma-x': 'valFull' }, h('strong', null, '新事实'), h('div', null, c.newText || '—')),
            ),
            c.reason ? h('div', { 'data-ma-x': 'meta' }, cut(c.reason, 450)) : null,
            c.status === 'pending' ? h('div', { 'data-ma-x': 'previewActions' },
              conflictActions(c).map(([resolution, [label, consequence]]) => h('button', {
                key: resolution, 'data-ma-btn': '', type: 'button', disabled: !!busy, title: consequence,
                onClick: () => resolveConflict(c, resolution),
              }, label))) : null,
          ))
        }
        return items.map((c) => h('div', { key: 'v' + c.id, 'data-ma-x': 'item', style: { cursor: 'default' } },
          h('div', { 'data-ma-x': 'itemTop' },
            h('span', { 'data-ma-x': 'id' }, '#' + c.id),
            h('span', { 'data-ma-x': 'ent' }, c.message || '—'),
            h(MBadge, { tone: 'muted' }, (c.versions == null ? 0 : c.versions) + ' versions'),
          ),
          h('div', { 'data-ma-x': 'meta' }, (c.author || 'system') + ' · ' + fmtTime(c.createdAt)),
        ))
      }

      const renderDetail = () => {
        if (!sel) return null
        const shell = {
          'data-ma-x': 'detail', ref: detailNode, tabIndex: -1, role: 'region', 'aria-label': '记忆详情',
          onKeyDown: (event) => {
            if (event.key === 'Escape') { event.stopPropagation(); closeDetail(true) }
          },
        }
        const close = h('button', { 'data-ma-btn': '', type: 'button',
          style: { marginLeft: 'auto' }, onClick: () => closeDetail(true) }, '返回列表')
        if (sel.mode === 'loading' || sel.mode === 'error') {
          return h('div', shell,
            h('div', { 'data-ma-x': 'dhead' }, h('div', { 'data-ma-x': 'ttl' }, '事实 #' + sel.id), close),
            sel.mode === 'loading' ? h(LoadingState, { label: '正在读取详情' }) : h(EmptyState, {
              title: '详情加载失败', description: sel.error?.message,
            }, h('button', { 'data-ma-btn': '', type: 'button', onClick: () => openFact(sel.id) }, '重试详情')),
          )
        }
        if (sel.mode === 'episodic') {
          const it = sel.item || {}
          const outcome = it.outcome === 'failure' ? '失败' : (it.outcome === 'success' ? '成功' : (it.outcome === 'mixed' ? '部分成功' : '—'))
          return h('div', shell,
            h('div', { 'data-ma-x': 'dhead' },
              h('div', { 'data-ma-x': 'ttl' }, '情景 #' + it.id),
              it.outcome ? h(MBadge, { tone: it.outcome === 'failure' ? 'err' : 'ok' }, outcome) : null,
              it.lesson ? h(MBadge, { tone: 'brand' }, '有教训') : null,
              close,
            ),
            h('div', { 'data-ma-x': 'block' }, h('div', { 'data-ma-x': 'blockH' }, '摘要'), h('div', { 'data-ma-x': 'valFull' }, it.summary || '—')),
            it.goal ? h('div', { 'data-ma-x': 'block' }, h('div', { 'data-ma-x': 'blockH' }, '当时目标'), h('div', { 'data-ma-x': 'valFull' }, it.goal)) : null,
            it.cause ? h('div', { 'data-ma-x': 'block' }, h('div', { 'data-ma-x': 'blockH' }, '原因'), h('div', { 'data-ma-x': 'valFull' }, it.cause)) : null,
            it.fix ? h('div', { 'data-ma-x': 'block' }, h('div', { 'data-ma-x': 'blockH' }, '怎么修的'), h('div', { 'data-ma-x': 'valFull' }, it.fix)) : null,
            it.lesson ? h('div', { 'data-ma-x': 'block' }, h('div', { 'data-ma-x': 'blockH' }, '下次该怎么做'), h('div', { 'data-ma-x': 'valFull' }, it.lesson)) : null,
            it.context ? h('div', { 'data-ma-x': 'block' }, h('div', { 'data-ma-x': 'blockH' }, '原话'), h('div', { 'data-ma-x': 'valFull' }, it.context)) : null,
            h('div', { 'data-ma-x': 'block' }, h('div', { 'data-ma-x': 'blockH' }, '动作 / 结果'), h('div', { 'data-ma-x': 'valFull' }, (it.action || '—') + '\n→ ' + outcome)),
            it.origins && it.origins.length ? h('div', { 'data-ma-x': 'meta' },
              '来源事件：' + it.origins.map((origin) => '会话 ' + origin.sessionId + ' #' + origin.seq).join('、')) : null,
            it.summarizedBy ? h('div', { 'data-ma-x': 'meta' }, '归并至情景 #' + it.summarizedBy) : null,
            h('div', { 'data-ma-x': 'grid' },
              h('div', null, h('div', { 'data-ma-x': 'gk' }, 'importance'), h('div', { 'data-ma-x': 'gv' }, Number(it.importance || 0).toFixed(2))),
              h('div', null, h('div', { 'data-ma-x': 'gk' }, 'strength'), h('div', { 'data-ma-x': 'gv' }, Number(it.strength || 0).toFixed(2))),
              h('div', null, h('div', { 'data-ma-x': 'gk' }, '创建'), h('div', { 'data-ma-x': 'gv' }, fmtTime(it.createdAt))),
              h('div', null, h('div', { 'data-ma-x': 'gk' }, '状态'), h('div', { 'data-ma-x': 'gv' }, statusLabel(it.status))),
            ),
          )
        }
        if (sel.mode === 'procedure') {
          const it = sel.item || {}
          return h('div', shell,
            h('div', { 'data-ma-x': 'dhead' },
              h('div', { 'data-ma-x': 'ttl' }, '技能 #' + it.id),
              close,
            ),
            h('div', { 'data-ma-x': 'block' }, h('div', { 'data-ma-x': 'blockH' }, '名称'), h('div', { 'data-ma-x': 'valFull' }, it.name || '—')),
            h('div', { 'data-ma-x': 'block' }, h('div', { 'data-ma-x': 'blockH' }, '触发'), h('div', { 'data-ma-x': 'valFull' }, it.trigger || '—')),
            h('div', { 'data-ma-x': 'block' }, h('div', { 'data-ma-x': 'blockH' }, '策略'), h('div', { 'data-ma-x': 'valFull' }, it.policy || '—')),
            h('div', { 'data-ma-x': 'grid' },
              h('div', null, h('div', { 'data-ma-x': 'gk' }, '使用次数'), h('div', { 'data-ma-x': 'gv' }, String(it.usageCount == null ? 0 : it.usageCount))),
              h('div', null, h('div', { 'data-ma-x': 'gk' }, '成功率'), h('div', { 'data-ma-x': 'gv' }, it.successRate == null ? '—' : Number(it.successRate).toFixed(2))),
              h('div', null, h('div', { 'data-ma-x': 'gk' }, '状态'), h('div', { 'data-ma-x': 'gv' }, statusLabel(it.status))),
            ),
          )
        }
        const f = sel.fact || {}
        const allVersions = sel.versions || []
        // 读侧回写（retrieve 的 boost_access 会轻微衰减 confidence）在 VCS 里表现为
        // 一条条 auto: semantic.update。它们不是内容变更，详情里折叠掉，否则一次
        // 检索就刷 50 条，真正的改动被淹没。
        const contentKeys = ['value', 'status', 'entity', 'relation', 'trust', 'evidence_count']
        const versions = allVersions.filter((v) => {
          if (v.op !== 'update') return true
          const b = v.before || {}
          const a = v.after || {}
          return contentKeys.some((k) => JSON.stringify(b[k]) !== JSON.stringify(a[k]))
        })
        const folded = allVersions.length - versions.length
        const deps = sel.deps || []
        const conflicts = sel.conflicts || []
        const sources = sel.sources || []
        return h('div', shell,
          h('div', { 'data-ma-x': 'dhead' },
            h('div', { 'data-ma-x': 'ttl' }, '事实 #' + f.id),
            h(MBadge, { tone: f.status === 'active' ? 'ok' : 'muted' }, statusLabel(f.status)),
            close,
          ),
          h('div', { 'data-ma-x': 'block' },
            h('div', { 'data-ma-x': 'blockH' }, String(f.entity || '—') + ' · ' + String(f.relation || '—'),
              h('button', { 'data-ma-btn': '', style: { marginLeft: 'auto' }, onClick: () => copy(f.value) }, '复制')),
            h('div', { 'data-ma-x': 'valFull' }, f.value || '—'),
          ),
          h('div', { 'data-ma-x': 'grid' },
            h('div', null, h('div', { 'data-ma-x': 'gk' }, '置信度'), h('div', { 'data-ma-x': 'gv' }, typeof f.confidence === 'number' ? f.confidence.toFixed(2) : '—')),
            h('div', null, h('div', { 'data-ma-x': 'gk' }, '证据 / 命中'), h('div', { 'data-ma-x': 'gv' }, (f.evidenceCount == null ? 0 : f.evidenceCount) + ' / ' + (f.hitCount == null ? 0 : f.hitCount))),
            h('div', null, h('div', { 'data-ma-x': 'gk' }, '信任级别'), h('div', { 'data-ma-x': 'gv' }, f.trust || '—')),
            h('div', null, h('div', { 'data-ma-x': 'gk' }, '脏标记'), h('div', { 'data-ma-x': 'gv' }, f.dirty ? 'dirty' : 'clean')),
            h('div', null, h('div', { 'data-ma-x': 'gk' }, '生效'), h('div', { 'data-ma-x': 'gv' }, fmtTime(f.validFrom))),
            h('div', null, h('div', { 'data-ma-x': 'gk' }, '版本数'), h('div', { 'data-ma-x': 'gv' }, String(f.versionCount == null ? versions.length : f.versionCount))),
          ),
          ['active', 'pending', 'archived'].includes(f.status) ? h('div', { 'data-ma-x': 'previewActions' },
            h('button', {
              'data-ma-btn': '', 'data-danger': f.status !== 'archived' ? '' : undefined,
              type: 'button', disabled: !!busy,
              onClick: () => actFact(f.status === 'archived'),
            }, f.status === 'archived' ? '恢复为生效' : '归档这条事实'),
          ) : null,
          h('div', { 'data-ma-x': 'block' },
            h('div', { 'data-ma-x': 'blockH' }, '版本时间线（' + versions.length + ' 条内容变更' + (folded ? '，已折叠 ' + folded + ' 条读侧计数更新' : '') + '）'),
            versions.length ? versions.map((v) => h('div', { 'data-ma-x': 'ver', key: 'v' + v.id },
              h('div', { 'data-ma-x': 'vmeta' }, 'v' + v.id + ' · ' + (v.op || '?') + ' · ' + (v.message || '')),
              h('div', { 'data-ma-x': 'vmeta' }, fmtTime(v.createdAt) + ' · commit #' + (v.commitId == null ? '—' : v.commitId)),
              h('div', { 'data-ma-x': 'vchg' }, changed(v)),
            )) : h('div', { 'data-ma-x': 'meta' }, '没有版本记录'),
          ),
          deps.length ? h('div', { 'data-ma-x': 'block' },
            h('div', { 'data-ma-x': 'blockH' }, '依赖'),
            deps.map((d, i) => h('div', { 'data-ma-x': 'meta', key: 'd' + i }, (d.depKind || '?') + ' @ ' + (d.depRef || '?'))),
          ) : null,
          conflicts.length ? h('div', { 'data-ma-x': 'block' },
            h('div', { 'data-ma-x': 'blockH' }, '相关冲突'),
            conflicts.map((c) => h('div', { 'data-ma-x': 'meta', key: 'fc' + c.conflictId },
              '#' + c.conflictId + ' · ' + (c.status || '') + (c.resolution ? ' · ' + c.resolution : ''))),
          ) : null,
          sources.length ? h('div', { 'data-ma-x': 'block' },
            h('div', { 'data-ma-x': 'blockH' }, '来源事件'),
            h('div', { 'data-ma-x': 'meta' }, sources.join('、')),
          ) : null,
        )
      }

      const renderError = () => {
        const currentError = visibleError || err
        if (!currentError) return null
        const e = typeof currentError === 'string' ? { message: currentError } : currentError
        return h('div', { key: 'err', 'data-ma-x': 'err', role: 'alert' },
          h('div', { 'data-ma-x': 'errTop' }, e.message || '请求失败'),
          (e.code || e.status) ? h('div', { 'data-ma-x': 'errMeta' },
            [e.code ? '错误码 ' + e.code : null, e.status ? 'HTTP ' + e.status : null].filter(Boolean).join(' · ')) : null,
          e.hint ? h('div', { 'data-ma-x': 'errHint' }, e.hint) : null,
          e.retryable ? h('div', { 'data-ma-x': 'errHint' }, '可以重试读取，或点「诊断」查看连接状态。') : null,
          h('div', { 'data-ma-x': 'errAct' },
            h('button', { 'data-ma-btn': '', 'data-primary': '', type: 'button', onClick: retryAll }, '重试'),
            h('button', { 'data-ma-btn': '', type: 'button', onClick: diagnose }, '诊断'),
          ),
          diag ? h('pre', { 'data-ma-x': 'diag' }, diag) : null,
        )
      }

      const pager = searchable && (total > LIMIT || offset > 0) ? h('nav', { 'data-ma-x': 'ft', 'aria-label': '记忆列表分页' },
        h('button', { 'data-ma-btn': '', type: 'button', disabled: offset <= 0 || listPending,
          onClick: () => changePage(Math.max(0, offset - LIMIT)) }, '上一页'),
        h('span', { 'data-ma-x': 'meta' }, '第 ' + (Math.floor(offset / LIMIT) + 1) + ' 页'),
        h('button', { 'data-ma-btn': '', type: 'button', disabled: listPending || offset + LIMIT >= total,
          onClick: () => changePage(offset + LIMIT) }, '下一页'),
      ) : null

      const changePanel = (next) => {
        if (next === panel) return
        if (next === 'lab') {
          setVisitedLab(true)
          setBackToPreview(false)
        }
        setPanel(next)
      }
      const browseFromPreview = (query) => {
        setBackToPreview(true)
        setPanel('browse')
        changeList('semantic', 'all', 0, query)
        requestAnimationFrame(() => searchNode.current?.focus())
      }
      const currentUser = users.find((item) => item.current)
      const otherUsers = users.filter((item) => !item.current)

      return h('div', { 'data-ma-x': 'root' },
        h('div', { 'data-ma-x': 'hd' },
          h('div', { 'data-ma-x': 'ttl' }, '记忆库'),
          h(MSeg, {
            label: '记忆库视图', value: panel, onChange: changePanel,
            options: [
              { value: 'browse', label: '浏览' },
              ...(sessionId ? [{ value: 'workspace', label: '工作区与历史' }] : []),
              { value: 'lab', label: '召回预览' },
              { value: 'tokens', label: '用量' },
            ],
          }),
          panel === 'browse' ? h('div', { 'data-ma-x': 'badges' },
            users.length > 1 ? h('label', { 'data-ma-x': 'userPick', title: '切换当前浏览的用户记忆库；只换本次请求的库，不改全局设置' },
              h('span', null, '记忆库'),
              h('select', {
                'data-ma-in': '', 'aria-label': '切换用户记忆库', value: userId, disabled: !!busy,
                onChange: (event) => changeUser(event.target.value),
              },
                h('option', { value: '' }, '跟随当前' + (currentUser?.name ? '（' + currentUser.name + '）' : '')),
                otherUsers.map((item) => h('option', { key: item.id, value: item.id },
                  item.name + (item.name === item.id ? '' : '（' + item.id + '）'))),
              )) : null,
            oc.open > 0 ? h(MBadge, { tone: 'warn', onClick: () => jump('conflicts') },
              '待裁决 ' + oc.open + ' 条') : null,
            h('button', { 'data-ma-btn': '', type: 'button', disabled: listPending || !!busy,
              onClick: retryAll }, '刷新列表'),
          ) : null,
        ),
        panel === 'workspace' ? h(WorkspaceMemory, { ctx, sessionId, key: sessionId }) : null,
        panel === 'tokens' ? h(TokenDashboard, { key: 'tokens', userId }) : null,
        visitedLab ? h('div', { 'data-ma-x': 'panel', hidden: panel !== 'lab' },
          h(LabView, { embedded: true, defaultUserId: userId, onBrowseFacts: browseFromPreview, onOpenEmbedding: () => setEmbedSettings(true) })) : null,
        embedSettings ? h(EmbedSettingsDialog, { onClose: () => setEmbedSettings(false) }) : null,
        h('div', { 'data-ma-x': 'panel', hidden: panel !== 'browse' },
          backToPreview ? h('div', { 'data-ma-x': 'notice', 'data-tone': 'neutral' },
            h('span', null, '正在按关键词查事实'),
            h('button', { 'data-ma-btn': '', type: 'button', onClick: () => changePanel('lab') }, '返回召回预览')) : null,
          note ? h('div', { key: 'note', 'data-ma-x': 'note' },
            h('span', { role: 'status' }, note),
            archivedFact ? h('button', { 'data-ma-btn': '', type: 'button', disabled: !!busy,
              onClick: () => actFact(true, archivedFact) }, '恢复刚归档的事实') : null) : null,
          renderError(),
          renderAutogen(),
          renderAnalysis(),
          kind === 'probes' && ov && ov.latestAnalysis ? h('div', { key: 'lastA', 'data-ma-x': 'meta' },
            '上次分片分析 #' + (ov.latestAnalysis.runId == null ? '—' : ov.latestAnalysis.runId)
            + ' · ' + (ov.latestAnalysis.status || '—')
            + ' · ' + fmtTime(ov.latestAnalysis.finishedAt || ov.latestAnalysis.startedAt)
            + ' · ' + (ov.latestAnalysis.factCount == null ? 0 : ov.latestAnalysis.factCount) + ' 条 / '
            + (ov.latestAnalysis.shardCount == null ? 0 : ov.latestAnalysis.shardCount) + ' 片'
            + ' · LLM ' + (ov.latestAnalysis.llmStatus || '—')) : null,
          h('div', { key: 'bar', 'data-ma-x': 'bar' },
            h('div', { 'data-ma-x': 'categories' },
              h(MSeg, {
                label: '记录类型', value: kind === 'lessons' ? 'episodic' : kind, onChange: pickKind,
                options: [
                  { value: 'semantic', label: '事实' }, { value: 'episodic', label: '情景' },
                  { value: 'procedural', label: '技能' }, { value: 'conflicts', label: '冲突' },
                  { value: 'vcs', label: '版本' }, { value: 'probes', label: '探针' },
                ],
              }),
            ),
            ['episodic', 'lessons'].includes(kind) ? h('button', {
              'data-ma-x': 'chip', type: 'button', 'data-on': kind === 'lessons' ? '' : undefined,
              'aria-pressed': kind === 'lessons', onClick: () => pickKind(kind === 'lessons' ? 'episodic' : 'lessons'),
            }, '失败与教训') : null,
            searchable ? h('div', { 'data-ma-x': 'filterSearch' },
              h('input', { 'data-ma-x': 'search', ref: searchNode, type: 'search', value: q,
                placeholder: BROWSE_SEARCH[kind], 'aria-label': BROWSE_SEARCH[kind],
                onChange: (event) => changeSearch(event.target.value) }),
              q ? h('button', { 'data-ma-btn': '', type: 'button',
                onClick: () => { changeSearch(''); searchNode.current?.focus() } }, '清除') : null,
            ) : null,
            kind === 'semantic' ? h('select', { 'data-ma-in': '', 'data-ma-x': 'statusSelect', 'aria-label': '事实状态',
              value: status, onChange: (event) => changeStatus(event.target.value) },
              FACT_STATUS.map((item) => h('option', { key: item.value, value: item.value }, item.label))) : null,
            (kind === 'episodic' || kind === 'lessons' || kind === 'procedural') ? h('button', {
              'data-ma-x': 'chip', type: 'button', 'data-on': status === 'active' ? '' : undefined,
              'aria-pressed': status === 'active', onClick: () => changeStatus(status === 'active' ? 'all' : 'active'),
            }, '只看生效中') : null,
            kind === 'conflicts' ? [
              { value: 'pending', label: '待裁决' },
              { value: 'all', label: '全部' },
            ].map((s) => h('button', {
              key: s.value, type: 'button', 'data-ma-x': 'chip', 'data-on': status === s.value ? '' : undefined,
              'aria-pressed': status === s.value, onClick: () => changeStatus(s.value),
            }, s.label)) : null,
            kind === 'conflicts' && status === 'pending' ? h('button', {
              'data-ma-btn': '', 'data-primary': '', type: 'button', disabled: !!busy || !total,
              onClick: resolveAllConflicts,
            }, busy === 'conflict-all' ? 'AI 裁决中…' : 'AI Agent 全部裁决') : null,
            h('span', { 'data-ma-x': 'count', role: 'status' }, listPending ? '读取中…' : (visibleList ? '共 ' + total + ' 条' : '')),
            kind === 'probes' ? h('button', { 'data-ma-btn': '', type: 'button', disabled: !!busy, onClick: analyzeProbes }, busy === 'autogen' ? '分析中…' : '分析记忆生成探针') : null,
            kind === 'probes' ? h('button', { 'data-ma-btn': '', 'data-primary': '', type: 'button', disabled: !!busy, onClick: analyzeShardedProbes }, busy === 'sharded' ? '分片分析中…（可能几分钟）' : '分片分析生成探针（LLM）') : null,
            kind === 'probes' ? h('button', { 'data-ma-btn': '', type: 'button', disabled: !!busy, onClick: reconcileProbes }, busy === 'reconcile' ? '合并中…' : '合并重复项') : null,
            kind === 'probes' ? h('button', { 'data-ma-btn': '', type: 'button', disabled: !!busy, onClick: runProbes }, busy === 'probes' ? '运行中…' : '立即运行探针') : null,
          ),
          visibleError && items.length ? h('div', { key: 'listNotice', 'data-ma-x': 'listNotice' }, '刷新失败，正在显示本筛选条件下的上次结果。') : null,
          h('div', { key: 'body', 'data-ma-x': 'body', 'data-has-detail': detailOpen ? '' : undefined },
            h('div', { 'data-ma-x': 'list', ref: listNode, role: 'region', 'aria-label': '记忆列表',
              'aria-busy': listPending }, renderList()),
            renderDetail(),
          ),
          pager,
        ),
      )
    }

    /* ── 主面板 ── */

    const MODEL_CHANNELS = [
      { key: 'chat', label: '主对话', note: '提取事实、生成摘要和判断冲突' },
      { key: 'maintenance', label: '维护通道', note: '整理和归并长期记忆' },
      { key: 'embed', label: '嵌入通道', note: '将查询和记忆转换成向量，用于语义检索' },
      { key: 'decision', label: '决策通道', note: '可选的 SystemOne 判定服务' },
    ]
    const KEY_SOURCES = {
      settings: '插件设置', file: '本地 .env', environment: '进程环境',
      dsh: 'DSH 凭证', chat: '主对话通道',
    }
    const MODEL_PROBE_MESSAGES = {
      missing_key: '缺少嵌入密钥',
      authentication: '认证失败，请核对该服务的 API Key',
      permission: '服务拒绝访问，请核对模型权限',
      rate_limit: '服务限流，请稍后重试',
      timeout: '等待服务响应超时',
      connection: '无法连接服务，请核对接口地址',
      invalid_response: '服务未返回有效向量，请核对接口和模型',
    }

    function ModelChannels({ channelOnly } = {}) {
      const [snapshot, setSnapshot] = useState(null)
      const [drafts, setDrafts] = useState({})
      const [feedback, setFeedback] = useState({})
      const [working, setWorking] = useState('')
      const [loadError, setLoadError] = useState('')
      const workRef = useRef(false)

      const load = useCallback(async () => {
        setLoadError('')
        const data = await call('/config')
        setSnapshot(data)
        return data
      }, [])
      const refresh = useCallback(() => {
        load().catch((e) => setLoadError(e.message))
      }, [load])
      useEffect(refresh, [refresh])

      const tell = (key, kind, text) => setFeedback((old) => ({ ...old, [key]: { kind, text } }))
      const patchDraft = (key, field, value) => {
        setDrafts((old) => ({ ...old, [key]: { ...old[key], [field]: value } }))
        setFeedback((old) => ({ ...old, [key]: null }))
      }
      const discard = (key) => {
        setDrafts((old) => ({ ...old, [key]: undefined }))
        setFeedback((old) => ({ ...old, [key]: null }))
      }
      const perform = async (key, action, fn) => {
        if (workRef.current) return
        workRef.current = true
        setWorking(key + ':' + action)
        try { await fn() }
        catch (e) { tell(key, 'err', e.message) }
        finally { workRef.current = false; setWorking('') }
      }

      const testModel = async (key, input, label) => {
        const result = await call('/models/test', {
          method: 'POST', headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ channel: key, ...input }),
        }, { acceptFailedResult: true })
        const reason = MODEL_PROBE_MESSAGES[result.code] || result.error || '连接测试失败'
        const status = result.status && result.status >= 400 ? ' · HTTP ' + result.status : ''
        const extra = result.detail && result.detail !== reason ? ' · ' + result.detail : ''
        tell(key, result.ok ? 'ok' : 'err', label + ' · ' + (result.ok
          ? '连接成功 · ' + (result.detail || '正常') + ' · ' + result.latencyMs + ' ms'
          : reason + status + extra))
      }

      const saveAndTest = (key, patch) => perform(key, 'save', async () => {
        try {
          await call('/config', {
            method: 'POST', headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ patch }),
          })
        } catch (e) {
          tell(key, 'err', '保存失败 · ' + e.message)
          return
        }
        discard(key)
        try { await load() }
        catch (e) { tell(key, 'err', '已保存，重新读取配置失败 · ' + e.message); return }
        try { await testModel(key, {}, '已保存') }
        catch (e) { tell(key, 'err', '已保存，连接测试失败 · ' + e.message) }
      })

      const preset = () => perform('preset', 'save', async () => {
        const result = await call('/preset', {
          method: 'POST', headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ id: 'opencode-go' }),
        })
        await load()
        setDrafts({})
        setFeedback({})
        tell('preset', result.keyFound ? 'ok' : 'err', result.note || '已应用 OpenCode Go 预设')
      })

      if (!snapshot) return loadError
        ? h(EmptyState, { title: '模型配置读取失败', description: loadError },
          h('button', { 'data-ma-btn': '', type: 'button', onClick: refresh }, '重新读取'))
        : h(LoadingState, { label: '正在读取模型通道' })

      const cfg = snapshot.config
      const channels = MODEL_CHANNELS.filter((ch) => !channelOnly || ch.key === channelOnly)
      const hasDraft = Object.values(drafts).some(Boolean)
      return h('div', { 'data-ma-sec': '', 'data-ma-models': '' },
        !channelOnly ? h('div', { 'data-ma-model-header': '' },
          h('div', { 'data-ma-h': '' }, '模型通道'),
          h('button', { 'data-ma-btn': '', type: 'button', disabled: !!working || hasDraft,
            onClick: preset }, working.startsWith('preset:') ? '应用中…' : '应用 OpenCode Go 预设')) : null,
        !channelOnly ? h('div', { 'data-ma-note': '' }, '每个通道都可以单独填地址、模型和密钥；留空就继承默认配置。OpenCode Go 预设只切地址和模型，并清空插件里旧的主对话/维护 Key，改从 DSH 凭证读取，避免旧 Key 串到新网关。') : null,
        feedback.preset ? h('div', { 'data-ma-msg': '', 'data-kind': feedback.preset.kind, role: 'status' }, feedback.preset.text) : null,
        channels.map((ch) => {
          const key = ch.key
          const defaults = {
            baseUrl: cfg[key + 'BaseUrl'] || '', model: cfg[key + 'Model'] || '', apiKey: '',
          }
          const effective = snapshot.models?.[key] || {}
          const draft = { ...defaults, ...drafts[key] }
          const patch = {}
          const probeInput = {}
          for (const [field, suffix] of [['baseUrl', 'BaseUrl'], ['model', 'Model'], ['apiKey', 'ApiKey']]) {
            const value = draft[field].trim()
            if (value !== defaults[field].trim()) {
              patch[key + suffix] = value
              probeInput[field] = value
            }
          }
          const changed = Object.keys(patch).length > 0
          const feedbackItem = feedback[key]
          const source = KEY_SOURCES[effective.keySource] || (cfg['has' + key[0].toUpperCase() + key.slice(1) + 'Key']
            ? '插件设置' : key === 'embed' && snapshot.runtime?.hasEmbedEnvKey ? '本地 .env' : '未配置')
          return h('section', { key, 'data-ch': key, 'aria-label': ch.label },
            h('div', { 'data-ma-model-header': '' },
              h('div', { 'data-ma-label': '' }, ch.label),
              changed ? h(MBadge, { tone: 'warn' }, '未保存') : null),
            h('div', { 'data-ma-note': '' }, ch.note),
            h('div', { 'data-ma-model-current': '' },
              h('span', null, '当前配置 ', h('strong', null, effective.model || defaults.model || '随服务设置')),
              h('span', null, '密钥来源 ', h('strong', null, source))),
            h('div', { 'data-ma-note': '' }, '「当前配置」是实际在用的模型；「密钥来源」说明 Key 是从插件设置、.env 还是环境变量读到的。'),
            h('div', { 'data-ma-channel-fields': '' },
              [['baseUrl', '接口地址', effective.baseUrl || '使用服务默认地址',
                '服务商给的基础地址，通常以 /v1 结尾；留空用默认。'],
                ['model', '模型名', effective.model || '使用默认模型',
                  '服务商控制台里的模型 ID，例如 BAAI/bge-m3；留空用默认。'],
                ['apiKey', 'API Key', source === '未配置' ? '输入此服务的密钥' : '留空保留现有密钥',
                  '只保存在本机；留空表示不改动已保存的密钥。']].map(([field, label, placeholder, note]) =>
                h('label', { key: field }, label, h('input', {
                  'data-ma-in': '', type: field === 'apiKey' ? 'password' : 'text',
                  'aria-label': ch.label + ' ' + label, placeholder, value: draft[field],
                  autoComplete: field === 'apiKey' ? 'new-password' : 'off',
                  spellCheck: false, disabled: !!working,
                  onChange: (event) => patchDraft(key, field, event.target.value),
                }), h('span', { 'data-ma-note': '' }, note))),
            ),
            h('div', { 'data-ma-model-actions': '' },
              changed ? h('button', { 'data-ma-btn': '', 'data-primary': '', type: 'button',
                disabled: !!working, onClick: () => saveAndTest(key, patch) },
              working === key + ':save' ? '保存并测试中…' : '保存并测试') : null,
              h('button', { 'data-ma-btn': '', type: 'button', disabled: !!working,
                onClick: () => perform(key, 'test', () => testModel(key, probeInput, changed ? '草稿测试' : '已保存配置')) },
              working === key + ':test' ? '测试中…' : changed ? '仅测试草稿' : '测试已保存配置'),
              changed ? h('button', { 'data-ma-btn': '', type: 'button', disabled: !!working,
                onClick: () => discard(key) }, '放弃修改') : null,
            ),
            h('div', { 'data-ma-note': '' }, '保存并测试=写入配置并立刻验证；仅测试草稿=只验证当前输入，不保存；放弃修改=恢复成已保存的值。'),
            feedbackItem ? h('div', { 'data-ma-msg': '', 'data-kind': feedbackItem.kind, role: 'status' }, feedbackItem.text) : null)
        }),
      )
    }

    function EmbedSettingsDialog({ onClose }) {
      const dialog = useRef(null)
      useEffect(() => {
        const node = dialog.current
        node.showModal()
        return () => { if (node.open) node.close() }
      }, [])
      return h('dialog', { ref: dialog, 'data-ma-page': '', 'data-ma-dialog': '',
        'aria-labelledby': 'ma-embed-dialog-title', onClose },
        h('div', { 'data-ma-dialog-head': '' },
          h('h2', { id: 'ma-embed-dialog-title' }, '嵌入设置'),
          h('button', { 'data-ma-btn': '', type: 'button', onClick: () => dialog.current.close() }, '返回预览')),
        h(ModelChannels, { channelOnly: 'embed' }),
      )
    }

    function Panel(props) {
      const [section, setSection] = useState('general')
      const [cfg, setCfg] = useState(null)
      const [stats, setStats] = useState(null)
      const [busy, setBusy] = useState('')
      const [msg, setMsg] = useState(null)
      const [confirm, setConfirm] = useState('')
      const [probeOut, setProbeOut] = useState('')
      const [maint, setMaint] = useState('reembed')
      /** 已有备份列表 */
      const [backups, setBackups] = useState([])
      /** 宿主解析后的后端信息：内置/外部、数据目录 */
      const [runtime, setRuntime] = useState(null)
      /** 最近一次自动召回 */
      const [recallLast, setRecallLast] = useState(null)
      /** 维护调度快照：上次尝试/成功/失败、下次计划、当前锁（随 /config 返回） */
      const [schedule, setSchedule] = useState(null)
      const say = (kind, text) => setMsg({ kind, text })

      const loadConfig = useCallback(async () => {
        try {
          const data = await call('/config')
          setCfg(data.config)
          setRuntime(data.runtime || null)
          setSchedule(data.schedule || null)
        } catch (e) {
          say('err', `读配置失败：${e.message}`)
        }
      }, [])

      const loadStats = useCallback(async () => {
        try {
          const data = await call('/stats')
          setStats(data.stats)
        } catch (e) {
          setStats({})   // 失败置空对象：显示 —，区分于「加载中」的 …
        }
      }, [])

      useEffect(() => { loadConfig(); loadStats(); loadBackups(); loadRecallLast() }, [loadConfig, loadStats])

      /** 保存：由宿主侧代写配置（浏览器侧没有 settings 服务，实测拿不到） */
      const save = async (patch) => {
        try {
          await call('/config', {
            method: 'POST',
            headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ patch }),
          })
          setCfg((c) => ({ ...c, ...patch }))
          // 路径类字段会改变「内置/外部」判定与数据目录，保存后重新拉一次 runtime
          if ('projectPath' in patch || 'pythonPath' in patch) loadConfig()
          say('ok', '已保存')
          return true
        } catch (e) {
          say('err', `保存失败：${e.message}`)
          return false
        }
      }

      const setLocal = (k, v) => setCfg((c) => ({ ...(c || {}), [k]: v }))

      /**
       * 维护任务状态一行：运行中 / 上次成功 / 上次失败 / 上次跳过 + 下次计划。
       * 数据来自 /config 的 schedule（宿主侧 lib/schedule.js 的唯一快照），
       * 面板不再自己解析 schedule-state.json。
       */
      const scheduleLine = (kind, label) => {
        const job = (schedule && schedule.jobs && schedule.jobs[kind]) || {}
        const parts = []
        if (job.running) parts.push('运行中')
        if (job.lastSuccess) parts.push('上次成功 ' + fmtTime(job.lastSuccess))
        if (job.lastFailure) parts.push('上次失败 ' + fmtTime(job.lastFailure))
        if (job.lastSkip && job.lastSkip.reason) {
          parts.push('上次跳过 ' + fmtTime(job.lastSkip.at) + '（' + skipReasonText(job.lastSkip.reason) + '）')
        }
        if (job.nextRun) parts.push('下次 ' + fmtTime(job.nextRun))
        if (!parts.length) parts.push('还没有运行记录')
        return label + '：' + parts.join(' · ')
      }

      /** 拉最近一次自动召回的内容 */
      const loadRecallLast = async () => {
        try {
          const r = await call('/recall/last')
          setRecallLast(r)
        } catch { /* 拿不到就保持旧值 */ }
      }

      /** 维护命令：先预览，真要写必须手输 APPLY */
      const loadBackups = async () => {
        try {
          const r = await call('/backups')
          setBackups(r.files || [])
        } catch { /* 列表拿不到不影响主流程 */ }
      }

      /** 立即做一次在线热备份 */
      const runBackup = async () => {
        setBusy('backup')
        try {
          const r = await call('/backup', { method: 'POST' })
          if (r.ok) {
            say('ok', '备份完成')
            await loadBackups()
          } else {
            say('err', `备份失败：${r.error || '未知原因'}`)
          }
        } catch (e) {
          say('err', e.message)
        } finally { setBusy('') }
      }

      /** 维护命令：先预览，真要写必须手输 APPLY */
      const runMaint = async (apply) => {
        let word
        if (apply) {
          word = window.prompt(`这会真正改写数据库（${maint} --apply），不可撤销。\n输入 APPLY 确认：`)
          if (word !== 'APPLY') { say('err', '已取消'); return }
        }
        setBusy('maint')
        try {
          const r = await call('/maintenance', {
            method: 'POST',
            headers: { 'content-type': 'application/json' },
            body: JSON.stringify({ command: maint, apply, confirm: word }),
          })
          say('ok', apply ? `已执行 ${maint}` : `${maint} 预览完成（未改动任何数据）`)
          setProbeOut(r.output || '')
        } catch (e) {
          say('err', `执行失败：${e.message}`)
        } finally { setBusy('') }
      }

      if (!cfg) {
        return h('div', { 'data-ma-page': '' },
          h('div', { 'data-ma-note': '' }, msg ? msg.text : '读取配置中…'))
      }

      const off = !cfg.enabled

      return h('div', { 'data-ma-page': '' },

        /* 总开关 */
        h('div', { 'data-ma-row': '' },
          h('div', { 'data-ma-grow': '' },
            h('div', { 'data-ma-label': '', style: { fontWeight: 500 } }, '记忆系统'),
            h('div', { 'data-ma-note': '' },
              off ? '已关闭：工具、提示词、接口全部卸载' : '已启用：模型可检索与写入长期记忆'),
          ),
          h(Toggle, {
            on: !!cfg.enabled, title: '记忆系统总开关',
            onChange: (v) => save({ enabled: v }),
          }),
        ),

        msg ? h('div', { role: msg.kind === 'err' ? 'alert' : 'status', 'data-ma-msg': '', 'data-kind': msg.kind }, msg.text) : null,

        h(MSeg, { label: '设置分组', value: section, onChange: (next) => { setSection(next); setConfirm('') }, options: [
          { value: 'general', label: '常用设置' },
          { value: 'models', label: '模型通道' },
          { value: 'maintenance', label: '维护与备份' },
        ] }),
        probeOut ? h('details', { open: true, 'data-ma-x': 'disclosure' },
          h('summary', null, '操作结果'), h('pre', { 'data-ma-pre': '' }, probeOut)) : null,

        /* 状态 */
        section === 'general' && h('div', { 'data-ma-sec': '', 'data-ma-dim': off ? '' : undefined },
          h('div', { 'data-ma-h': '' }, '库状态'),
          h('div', { 'data-ma-card': '' },
            h('div', { 'data-ma-stat': '' },
              h('div', { 'data-ma-num': '' }, stats ? (stats.episodic ?? '—') : '…'),
              h('div', { 'data-ma-cap': '' }, '情景记忆'),
            ),
            h('div', { 'data-ma-stat': '' },
              h('div', { 'data-ma-num': '' }, stats ? (stats.semantic ?? '—') : '…'),
              h('div', { 'data-ma-cap': '' }, '语义记忆'),
            ),
            h('div', { 'data-ma-stat': '' },
              h('div', { 'data-ma-num': '' }, stats ? (stats.sessions ?? '—') : '…'),
              h('div', { 'data-ma-cap': '' }, '会话缓存'),
            ),
            h('div', { 'data-ma-stat': '', style: { marginLeft: 'auto' } },
              h('div', { 'data-ma-num': '', style: { fontSize: '13px' } }, stats ? (stats.user || cfg.userId || 'default') : '…'),
              h('div', { 'data-ma-cap': '' }, '当前用户'),
            ),
          ),
          h('div', { 'data-ma-note': '' }, '情景记忆=聊天片段；语义记忆=提炼后的事实；会话缓存=会话索引；当前用户=正在使用的数据库分库。'),
          h('div', { 'data-ma-row': '', style: { gap: '8px' } },
            h('button', {
              'data-ma-btn': '', disabled: off || busy === 'probe',
              onClick: async () => {
                setBusy('probe'); setProbeOut('')
                try {
                  // force=1：用户点了就是要真测，别给 60 秒内的缓存
                  const r = await call('/probe?force=1')
                  if (r.ok) { say('ok', `连接正常（${r.elapsedMs} ms）`); setProbeOut(r.status || '') }
                  else { say('err', `连接失败：${r.error}`); setProbeOut('') }
                } catch (e) { say('err', e.message) }
                finally { setBusy(''); loadStats() }
              },
            }, busy === 'probe' ? '测试中…' : '测试连接'),
            h('button', {
              'data-ma-btn': '', disabled: off,
              onClick: () => { loadStats(); say('ok', '已刷新') },
            }, '刷新状态'),
          ),
          h('div', { 'data-ma-note': '' }, '测试连接=检查后端是否可用；刷新状态=重新读取记忆条数。'),
        ),

        /* 连接 */
        section === 'general' && h('div', { 'data-ma-sec': '', 'data-ma-dim': off ? '' : undefined },
          h('div', { 'data-ma-h': '' }, '连接'),
          h(Field, {
            label: '项目路径（后端源码）',
            note: '不是聊天的工作区。一般留空，用插件自带后端；只有想接入一份已有的 memory-agent 源码时，才填它的文件夹绝对路径。',
          },
            h('input', {
              'data-ma-in': '', value: cfg.projectPath ?? '',
              placeholder: '留空即用内置后端',
              onChange: (e) => setLocal('projectPath', e.target.value),
              onBlur: (e) => save({ projectPath: e.target.value }),
            }),
          ),
          h(Field, { label: 'Python 可执行文件', note: '运行后端用的 Python。一般留空，用系统 PATH 里的 python；内置后端要求 Python 3.10 以上。' },
            h('input', {
              'data-ma-in': '', value: cfg.pythonPath ?? '',
              onChange: (e) => setLocal('pythonPath', e.target.value),
              onBlur: (e) => save({ pythonPath: e.target.value }),
            }),
          ),
          runtime
            ? h('div', { 'data-ma-note': '' },
              runtime.mode === 'managed'
                ? `当前后端：插件内置；数据目录：${runtime.dataDir}`
                : `当前后端：外部目录 ${runtime.projectPath}`,
              runtime.warning ? `（${runtime.warning}）` : '',
            )
            : null,
          h('div', { 'data-ma-row': '' },
            h(Field, { label: '配置档（--profile）', note: '可选。对应 memory-agent 的 config/<名字>.env；不确定就留空，用根目录的 .env。' },
              h('input', {
                'data-ma-in': '', value: cfg.profile ?? '', placeholder: '例如 bailian',
                onChange: (e) => setLocal('profile', e.target.value),
                onBlur: (e) => save({ profile: e.target.value }),
              }),
            ),
            h(Field, { label: '用户（--user）', note: '可选。多人共用一套数据、需要分开存储时才填；留空用默认库。' },
              h('input', {
                'data-ma-in': '', value: cfg.userId ?? '', placeholder: '例如 alice',
                onChange: (e) => setLocal('userId', e.target.value),
                onBlur: (e) => save({ userId: e.target.value }),
              }),
            ),
            h(Field, { label: '工作区用户路由', note: '可选。JSON：{"工作区绝对路径":"用户ID"}。命中的会话使用独立记忆库，其他会话仍用上面的用户。' },
              h('input', {
                'data-ma-in': '', value: cfg.sessionUserRoutes ?? '',
                placeholder: '{"C:/Users/example/.dsh-qqbot/workspace":"ke"}',
                onChange: (e) => setLocal('sessionUserRoutes', e.target.value),
                onBlur: (e) => save({ sessionUserRoutes: e.target.value }),
              }),
            ),
          ),
        ),

        /* 检索 */
        section === 'general' && h('div', { 'data-ma-sec': '', 'data-ma-dim': off ? '' : undefined },
          h('div', { 'data-ma-h': '' }, '检索'),
          h('div', { 'data-ma-row': '' },
            h(Field, { label: '默认返回条数', note: '模型查记忆时默认返回几条。越大召回越多，也更容易带进无关内容。' },
              h('input', {
                'data-ma-in': '', type: 'number', min: 1, max: 50, value: cfg.topK ?? 5,
                onChange: (e) => setLocal('topK', Number(e.target.value)),
                onBlur: (e) => save({ topK: Math.max(1, Number(e.target.value) || 5) }),
              }),
            ),
            h(Field, { label: '超时（毫秒）', note: '单次检索最多等多久。超过就报错，不会无限拖住对话。' },
              h('input', {
                'data-ma-in': '', type: 'number', min: 5000, step: 5000, value: cfg.timeoutMs ?? 120000,
                onChange: (e) => setLocal('timeoutMs', Number(e.target.value)),
                onBlur: (e) => save({ timeoutMs: Math.max(5000, Number(e.target.value) || 120000) }),
              }),
            ),
          ),
        ),

        section === 'models' && h(ModelChannels),

        /* 功能开关 */
        section === 'general' && h('div', { 'data-ma-sec': '', 'data-ma-dim': off ? '' : undefined },
          h('div', { 'data-ma-h': '' }, '功能'),
          h('div', { 'data-ma-row': '' },
            h('div', { 'data-ma-grow': '' },
              h('div', { 'data-ma-label': '' }, '注册记忆工具'),
              h('div', { 'data-ma-note': '' }, '让模型能调用 memory_* 工具。关掉后，模型不能主动查记忆或写记忆。'),
            ),
            h(Toggle, { title: '注册记忆工具', on: !!cfg.registerTools, onChange: (v) => save({ registerTools: v }) }),
          ),
          h('div', { 'data-ma-row': '' },
            h('div', { 'data-ma-grow': '' },
              h('div', { 'data-ma-label': '' }, '注入系统提示词'),
              h('div', { 'data-ma-note': '' }, '在系统提示里告诉模型什么时候该查、什么时候该写。关掉后，模型更容易忘记用记忆。'),
            ),
            h(Toggle, { title: '注入系统提示词', on: !!cfg.injectPrompt, onChange: (v) => save({ injectPrompt: v }) }),
          ),
          h('div', { 'data-ma-row': '' },
            h('div', { 'data-ma-grow': '' },
              h('div', { 'data-ma-label': '' }, '注册 skill'),
              h('div', { 'data-ma-note': '' }, '把记忆使用说明作为可加载技能。一般保持开启。'),
            ),
            h(Toggle, { title: '注册 skill', on: !!cfg.registerSkill, onChange: (v) => save({ registerSkill: v }) }),
          ),
          h('div', { 'data-ma-row': '' },
            h('div', { 'data-ma-grow': '' },
              h('div', { 'data-ma-label': '' }, '暴露本地面板接口'),
              h('div', { 'data-ma-note': '' }, '给设置页和记忆库页签提供本地接口。关掉后，本页的状态、测试和浏览都不可用。'),
            ),
            h(Toggle, { title: '暴露本地面板接口', on: !!cfg.exposeHttp, onChange: (v) => save({ exposeHttp: v }) }),
          ),
          h('div', { 'data-ma-row': '' },
            h('div', { 'data-ma-grow': '' },
              h('div', { 'data-ma-label': '' }, '自动记忆'),
              h('div', { 'data-ma-note': '' }, '每轮成功结束后，自动把本轮用户话发给维护模型提炼。默认开启；会产生 Token 消耗，云端通道还会把文本发出去。')),
            h(Toggle, { title: '自动记忆', on: cfg.autoMemory !== false, onChange: (v) => save({ autoMemory: v }) }),
          ),
          h('div', { 'data-ma-row': '' },
            h('div', { 'data-ma-grow': '' },
              h('div', { 'data-ma-label': '' }, '项目资料与项目卡片（实验）'),
              h('div', { 'data-ma-note': '' }, '实验功能。开启后读取当前工作区 README/AGENTS 的标题，并生成项目卡片。默认关闭。')),
            h(Toggle, { title: '项目资料与项目卡片', on: !!cfg.projectCards, onChange: (v) => save({ projectCards: v }) }),
          ),
          h('div', { 'data-ma-row': '' },
            h('div', { 'data-ma-grow': '' },
              h('div', { 'data-ma-label': '' }, '自动召回'),
              h('div', { 'data-ma-note': '' }, '每轮自动把相关记忆带进对话。关掉后，模型只能主动调用工具查。'),
            ),
            h(Toggle, { title: '自动召回', on: !!cfg.autoRecall, onChange: (v) => save({ autoRecall: v }) }),
          ),
          cfg.autoRecall ? h('div', { 'data-ma-row': '' },
            h(Field, { label: '触发方式', note: '每轮都查更稳，但每轮都会多一次检索；关键词模式更省，但可能漏。' },
              h('select', {
                'data-ma-in': '', value: cfg.autoRecallMode || 'always',
                onChange: (e) => save({ autoRecallMode: e.target.value }),
                style: { maxWidth: '170px' },
              },
                h('option', { value: 'always' }, '每轮都召回'),
                h('option', { value: 'keyword' }, '仅关键词命中'),
              ),
            ),
            h(Field, { label: '召回条数', note: '每轮最多带几条记忆。一般 3–5 条；越多越容易干扰回答。' },
              h('input', {
                'data-ma-in': '', type: 'number', min: 1, max: 10, value: cfg.autoRecallTopK ?? 3,
                onChange: (e) => setLocal('autoRecallTopK', Number(e.target.value)),
                onBlur: (e) => save({ autoRecallTopK: Math.max(1, Number(e.target.value) || 3) }),
              }),
            ),
            h(Field, { label: '召回超时（毫秒）', note: '自动召回最多等多久；超时就放弃本轮，不阻塞主对话。' },
              h('input', {
                'data-ma-in': '', type: 'number', min: 5000, step: 1000, value: cfg.autoRecallTimeoutMs ?? 25000,
                onChange: (e) => setLocal('autoRecallTimeoutMs', Number(e.target.value)),
                onBlur: (e) => save({ autoRecallTimeoutMs: Math.max(5000, Number(e.target.value) || 25000) }),
              }),
            ),
          ) : null,
          cfg.autoRecall ? h('div', { 'data-ma-row': '' },
            h('div', { 'data-ma-grow': '' },
              h('div', { 'data-ma-label': '' }, '相关性门槛'),
              h('div', { 'data-ma-note': '' }, '先判断问题是否真的需要记忆。关掉后，寒暄也可能带进无关记忆。'),
            ),
            h(Toggle, { title: '相关性门槛', on: cfg.autoRecallGate !== false, onChange: (v) => save({ autoRecallGate: v }) }),
          ) : null,
          cfg.autoRecall && cfg.autoRecallGate !== false ? h('div', { 'data-ma-row': '' },
            h(Field, { label: '最低向量相似度', note: '语义相似度门槛。调高更严格，容易什么都不带；调低更容易带回无关内容。' },
              h('input', {
                'data-ma-in': '', type: 'number', min: 0, max: 1, step: 0.05,
                value: cfg.autoRecallMinVec ?? 0.55,
                onChange: (e) => setLocal('autoRecallMinVec', Number(e.target.value)),
                onBlur: (e) => save({ autoRecallMinVec: Math.min(1, Math.max(0, Number(e.target.value) || 0.55)) }),
              }),
            ),
            h(Field, { label: '技能触发覆盖率', note: '技能命中词覆盖多少才注入。中文下默认 0.3；调高更严格。' },
              h('input', {
                'data-ma-in': '', type: 'number', min: 0, max: 1, step: 0.05,
                value: cfg.autoRecallMinSkillCoverage ?? 0.3,
                onChange: (e) => setLocal('autoRecallMinSkillCoverage', Number(e.target.value)),
                onBlur: (e) => save({
                  autoRecallMinSkillCoverage: Math.min(1, Math.max(0, Number(e.target.value) || 0.3)),
                }),
              }),
            ),
          ) : null,
          cfg.autoRecall && (cfg.autoRecallMode || 'always') === 'keyword' ? h('div', { 'data-ma-row': '' },
            h(Field, { label: '触发词', note: '关键词模式下，命中这些词才召回；用 | 分隔。' },
              h('input', {
                'data-ma-in': '', type: 'text', value: cfg.autoRecallHints ?? '',
                onChange: (e) => setLocal('autoRecallHints', e.target.value),
                onBlur: (e) => save({ autoRecallHints: e.target.value }),
              }),
            ),
          ) : null,
          h('div', { 'data-ma-row': '' },
            h('div', { 'data-ma-grow': '' },
              h('div', { 'data-ma-label': '' }, '探针定期分析'),
              h('div', { 'data-ma-note': '' }, '定期让维护模型分析记忆、生成或更新自动探针。关掉后仍可在探针页手动分析。'),
            ),
            h(Toggle, { title: '探针定期分析', on: !!cfg.probeAutoAnalyze, onChange: (v) => save({ probeAutoAnalyze: v }) }),
          ),
          cfg.probeAutoAnalyze ? h('div', { 'data-ma-row': '' },
            h(Field, { label: '分析间隔（小时）', note: '两次自动分析间隔多少小时。启动时发现已过期，会尽快补跑。' },
              h('input', {
                'data-ma-in': '', type: 'number', min: 1, max: 720,
                value: cfg.probeAutoAnalyzeHours ?? 24,
                onChange: (e) => setLocal('probeAutoAnalyzeHours', Number(e.target.value)),
                onBlur: (e) => save({ probeAutoAnalyzeHours: Math.max(1, Math.min(720, Number(e.target.value) || 24)) }),
              }),
            ),
            h(Field, { label: '每片事实数', note: '每次分析把多少条事实分一片。越大越省调用，但可能超出模型上下文。' },
              h('input', {
                'data-ma-in': '', type: 'number', min: 50, max: 5000, step: 50,
                value: cfg.probeShardMax ?? 500,
                onChange: (e) => setLocal('probeShardMax', Number(e.target.value)),
                onBlur: (e) => save({ probeShardMax: Math.max(50, Math.min(5000, Number(e.target.value) || 500)) }),
              }),
            ),
          ) : null,
          h('div', { 'data-ma-row': '' },
            h('div', { 'data-ma-grow': '' },
              h('div', { 'data-ma-label': '' }, '每天睡眠巩固'),
              h('div', { 'data-ma-note': '' }, '每天固定时间整理记忆（聚类、提炼、关联）。会写库，可能耗时几分钟。'),
            ),
            h(Toggle, { title: '每天睡眠巩固', on: !!cfg.sleepAuto, onChange: (v) => save({ sleepAuto: v }) }),
          ),
          cfg.sleepAuto ? h('div', { 'data-ma-row': '' },
            h(Field, { label: '执行时间（小时）', note: '本地时间几点开始（0–23）。与探针分析互斥，同时到点会错开。' },
              h('input', {
                'data-ma-in': '', type: 'number', min: 0, max: 23,
                value: cfg.sleepAutoHour ?? 4,
                onChange: (e) => setLocal('sleepAutoHour', Number(e.target.value)),
                onBlur: (e) => save({ sleepAutoHour: Math.max(0, Math.min(23, Number(e.target.value) || 0)) }),
              }),
            ),
          ) : null,
        ),

        /* 调度状态：维护锁 / 上次与下次 */
        section === 'maintenance' && h('div', { 'data-ma-sec': '', 'data-ma-dim': off ? '' : undefined },
          h('div', { 'data-ma-h': '' }, '调度状态'),
          h('div', { 'data-ma-note': '' }, '自动探针和睡眠巩固共用一个维护锁，避免同时改库。这里只显示上次/下次和运行状态，不在这里改设置。'),
          schedule
            ? h('div', { 'data-ma-grow': '' }, [
              h('div', { key: 'probe', 'data-ma-note': '' }, scheduleLine('probeAnalyze', '探针分析')),
              h('div', { key: 'sleep', 'data-ma-note': '' }, scheduleLine('sleep', '睡眠巩固')),
              schedule.running && schedule.lock
                ? h('div', {
                  key: 'busy', 'data-ma-note': '',
                  style: { color: 'var(--dsw-alias-state-warn-primary,#d97706)' },
                },
                  '正在运行：' + (schedule.lock.label || schedule.lock.kind || '维护任务')
                  + (schedule.lock.trigger === 'manual' ? '（手动）' : '（自动）')
                  + ' · 已 ' + Math.max(0, Math.round((Number(schedule.lock.runningMs) || 0) / 1000)) + ' 秒')
                : null,
              schedule.lastInterrupted
                ? h('div', { key: 'int', 'data-ma-note': '' },
                  '上次进程中断：' + (schedule.lastInterrupted.job || '未知任务')
                  + ' · ' + fmtTime(schedule.lastInterrupted.at) + '（锁已自动清理）')
                : null,
            ])
            : h('div', { 'data-ma-note': '' }, '调度状态尚未就绪（加载 /config 后显示）'),
          h('div', { 'data-ma-row': '', style: { gap: '8px' } },
            h('button', {
              'data-ma-btn': '', type: 'button', disabled: !!busy,
              onClick: () => loadConfig(),
            }, '刷新调度状态'),
          ),
        ),

        /* 高级操作 */
        section === 'maintenance' && h('div', { 'data-ma-sec': '', 'data-ma-dim': off ? '' : undefined },
          h('div', { 'data-ma-h': '' }, '高级操作'),
          h('div', { 'data-ma-note': '' }, '手动整理记忆、生成健康报告或做连通性诊断。整理会花几分钟，期间可以切走，但不要关窗口。'),
          h('div', { 'data-ma-row': '', style: { gap: '8px' } },
            h('button', {
              'data-ma-btn': '', disabled: !!busy,
              onClick: async () => {
                if (!window.confirm('睡眠巩固会跑 NREM×3 + REM，可能要好几分钟。现在开始？')) return
                setBusy('con'); say('ok', '正在整理…（可切走，别关窗口）')
                try {
                  const r = await call('/consolidate', { method: 'POST' })
                  say('ok', '整理完成'); setProbeOut(r.output || '')
                } catch (e) { say('err', `整理失败：${e.message}`) }
                finally { setBusy(''); loadStats() }
              },
            }, busy === 'con' ? '整理中…' : '整理记忆'),
            h('button', {
              'data-ma-btn': '', disabled: !!busy,
              onClick: async () => {
                try {
                  const r = await call('/run', {
                    method: 'POST',
                    headers: { 'content-type': 'application/json' },
                    body: JSON.stringify({ command: 'report' }),
                  })
                  setProbeOut(r.output || ''); say('ok', '健康报告已生成')
                } catch (e) { say('err', e.message) }
              },
            }, '健康报告'),
            h('button', {
              'data-ma-btn': '', disabled: !!busy,
              onClick: async () => {
                setBusy('diag'); setProbeOut('')
                try {
                  const r = await call('/diag', { method: 'POST' })
                  say(r.ok ? 'ok' : 'err', r.ok ? `诊断通过（${r.elapsedMs} ms）` : '诊断发现问题，见下方输出')
                  setProbeOut(r.output || r.error || '')
                } catch (e) { say('err', e.message) }
                finally { setBusy('') }
              },
            }, busy === 'diag' ? '诊断中…' : '连通性诊断'),
          ),
        ),

        /* 维护 */
        section === 'maintenance' && h('div', { 'data-ma-sec': '', 'data-ma-dim': off ? '' : undefined },
          h('div', { 'data-ma-h': '' }, '维护'),
          h('div', { 'data-ma-note': '' }, '迁移数据库前先点「预览」看会改什么；确认无误再点「执行」。执行会改写数据库。'),
          h('div', { 'data-ma-row': '', style: { gap: '8px' } },
            h('select', {
              'data-ma-in': '', value: maint,
              onChange: (e) => setMaint(e.target.value),
              style: { maxWidth: '190px' },
            },
              h('option', { value: 'reembed' }, 'reembed · 嵌入回填'),
              h('option', { value: 'resolve-entities' }, 'resolve-entities · 实体归一'),
              h('option', { value: 'rebuild-fts' }, 'rebuild-fts · 中文分词重建'),
              h('option', { value: 'dedupe-facts' }, 'dedupe-facts · 近重复合并'),
            ),
            h('div', { 'data-ma-note': '' }, 'reembed=重建向量；resolve-entities=合并同一实体的不同叫法；rebuild-fts=重建中文搜索索引；dedupe-facts=合并重复事实。'),
            h('button', {
              'data-ma-btn': '', disabled: !!busy,
              onClick: () => runMaint(false),
            }, busy === 'maint' ? '执行中…' : '预览'),
            h('button', {
              'data-ma-btn': '', 'data-danger': '', disabled: !!busy,
              onClick: () => runMaint(true),
            }, '执行'),
          ),
        ),

        /* 召回预览 */
        section === 'general' && h('div', { 'data-ma-sec': '' },
          h('div', { 'data-ma-h': '' }, '召回预览'),
          h('div', { 'data-ma-note': '' },
            '最近一次自动召回注入的内容。模型看得到、对话窗口里不显示 —— 这里是为了让你核对它到底喂了什么。'),
          (recallLast && recallLast.at)
            ? h('div', { 'data-ma-grow': '' },
              h('div', { 'data-ma-note': '' }, '查询：' + (recallLast.query || '—')),
              h('div', { 'data-ma-note': '' },
                '时间：' + new Date(recallLast.at).toLocaleString() + ' · ' + recallLast.length + ' 字符'
                // 团队模式下每个 agent 各有一份召回内容，这里标出这条属于谁
                + (recallLast.agent ? ' · 会话：' + recallLast.agent : '')
                + (recallLast.agents > 1 ? '（共 ' + recallLast.agents + ' 个在用）' : '')),
              h('pre', {
                style: {
                  maxHeight: '160px', overflow: 'auto', fontSize: '11px',
                  whiteSpace: 'pre-wrap', margin: '6px 0 0',
                  background: 'rgba(127,127,127,0.08)', padding: '8px', borderRadius: '6px',
                },
              }, (recallLast.text || '').slice(0, 1200)),
            )
            : h('div', { 'data-ma-note': '' }, '还没有召回记录 —— 打开自动召回后说一句话就会出现'),
          h('div', { 'data-ma-row': '', style: { gap: '8px' } },
            h('button', { 'data-ma-btn': '', disabled: !!busy, onClick: loadRecallLast }, '刷新'),
          ),
        ),

        /* 备份 */
        section === 'maintenance' && h('div', { 'data-ma-sec': '' },
          h('div', { 'data-ma-h': '' }, '备份'),
          h('div', { 'data-ma-note': '' }, '点一下就做在线热备份，不用停服务。文件写到数据目录；恢复时用它覆盖 memory.db。'),
          h('div', { 'data-ma-row': '', style: { gap: '8px' } },
            h('button', { 'data-ma-btn': '', disabled: !!busy, onClick: runBackup },
              busy === 'backup' ? '备份中…' : '立即备份'),
            h('button', { 'data-ma-btn': '', disabled: !!busy, onClick: loadBackups }, '刷新'),
            h('span', { 'data-ma-note': '', style: { marginLeft: 'auto' } },
              backups.length ? '共 ' + backups.length + ' 个' : '暂无备份'),
          ),
          backups.length ? h('div', {
            'data-ma-note': '',
            style: { maxHeight: '150px', overflowY: 'auto', marginTop: '6px' },
          }, backups.slice(0, 10).map((b) => h('div', {
            key: b.name,
            style: { display: 'flex', gap: '10px', fontSize: '11px', padding: '2px 0' },
          },
            h('span', {
              style: { flex: '1', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' },
            }, b.name),
            h('span', { style: { color: 'var(--ma-muted, #8b9bb4)', whiteSpace: 'nowrap' } },
              (b.size / 1048576).toFixed(1) + ' MB'),
          ))) : null,
        ),

        /* 危险区 */
        section === 'maintenance' && h('div', { 'data-ma-sec': '', 'data-ma-dim': off ? '' : undefined },
          h('div', { 'data-ma-h': '', style: { color: 'var(--dsw-alias-state-error-primary,#e24b4a)' } }, '危险区'),
          h('div', { 'data-ma-note': '' }, '主动遗忘会把相关记忆归档或降级；历史、审计和备份里仍可能保留旧副本。它不是撤销按钮。'),
          h('div', { 'data-ma-row': '', style: { gap: '8px' } },
            h('input', {
              'data-ma-in': '', placeholder: '输入 FORGET 确认', value: confirm,
              onChange: (e) => setConfirm(e.target.value), style: { maxWidth: '180px' },
            }),
            h('button', {
              'data-ma-btn': '', 'data-danger': '',
              disabled: confirm !== 'FORGET' || !!busy,
              onClick: async () => {
                setBusy('forget')
                try {
                  const r = await call('/forget', {
                    method: 'POST',
                    headers: { 'content-type': 'application/json' },
                    body: JSON.stringify({ confirm: 'FORGET' }),
                  })
                  say('ok', '遗忘已执行'); setProbeOut(r.output || ''); setConfirm('')
                } catch (e) { say('err', `遗忘失败：${e.message}`) }
                finally { setBusy(''); loadStats() }
              },
            }, busy === 'forget' ? '执行中…' : '主动遗忘'),
          ),
        ),
      )
    }

    /* ── 实时测试台 ── */

    const LAB_HISTORY_KEY = NS + ':lab-history'
    const MEMORY_KIND_LABEL = { semantic: '事实', episodic: '情景', procedural: '技能', working: '工作记忆' }

    const EMBEDDING_FALLBACK = {
      missing_key: '嵌入通道缺少密钥，本次使用本地降级检索。',
      authentication: '嵌入服务认证失败，本次使用本地降级检索。',
      permission: '嵌入服务拒绝访问，本次使用本地降级检索。',
      rate_limit: '嵌入服务限流，本次使用本地降级检索。',
      timeout: '嵌入服务响应超时，本次使用本地降级检索。',
      backoff: '嵌入服务连续失败后暂缓重试，本次使用本地降级检索。',
      invalid_response: '嵌入服务未返回有效向量，本次使用本地降级检索。',
      local_embedding_failed: '本地嵌入服务没有返回可用向量，本次使用降级检索。',
      no_provider: '当前使用本地降级检索。',
    }

    function LabView(props) {
      const embedded = !!(props && props.embedded)
      const [query, setQuery] = useState('')
      const [topK, setTopK] = useState(5)
      const [maxChars, setMaxChars] = useState('')
      const [pipeline, setPipeline] = useState('plugin')
      const [users, setUsers] = useState([])
      const [currentUser, setCurrentUser] = useState('')
      const [userId, setUserId] = useState(String(props.defaultUserId || ''))
      const [recallConfig, setRecallConfig] = useState(null)
      const [res, setRes] = useState(null)
      const [busy, setBusy] = useState('')
      const [err, setErr] = useState('')
      const [note, setNote] = useState('')
      const [baseline, setBaseline] = useState(null)
      const [run, setRun] = useState(null)
      const [failedOnly, setFailedOnly] = useState(false)
      const [hist, setHist] = useState([])
      const cancelRef = useRef(false)
      const runningRef = useRef(false)
      const queryNode = useRef(null)
      const composing = useRef(false)
      const requestKey = JSON.stringify([query.trim(), pipeline, pipeline === 'upstream' ? String(topK) : '', maxChars, userId])

      useEffect(() => {
        setUserId(String(props.defaultUserId || ''))
      }, [props.defaultUserId])

      useEffect(() => {
        try {
          const saved = JSON.parse(localStorage.getItem(LAB_HISTORY_KEY) || '[]')
          if (Array.isArray(saved)) setHist(saved.filter((x) => x && typeof x === 'object').slice(0, 10))
        } catch { /* storage is optional */ }
        call('/config').then(({ config }) => setRecallConfig(config)).catch(() => {})
        call('/memory/users').then((d) => {
          const list = Array.isArray(d?.users) ? d.users : []
          setUsers(list)
          setCurrentUser(String(d?.current || ''))
        }).catch(() => { /* 用户列表读不到时仍可预览当前库 */ })
        call('/memory/battery?set=baseline')
          .then((d) => {
            if (d.available === false) return
            const b = d.baseline || d.items || d
            setBaseline(Array.isArray(b) ? b[0] : b)
          })
          .catch(() => { /* 基线文件可能还没生成 */ })
        return () => { cancelRef.current = true }
      }, [])

      const keepHist = (entry) => {
        setHist((prev) => {
          const next = [entry].concat(prev).slice(0, 10)
          try { localStorage.setItem(LAB_HISTORY_KEY, JSON.stringify(next)) } catch (e) { /* 隐私模式可能禁写 */ }
          return next
        })
      }

      const clearHistory = () => {
        try {
          localStorage.removeItem(LAB_HISTORY_KEY)
          setHist([])
          setNote('已清除本机预览记录')
        } catch { setNote('无法清除本机预览记录') }
      }

      const fillQuery = (text, source, uid = '') => {
        setQuery(text || '')
        setPipeline(source === 'upstream' ? 'upstream' : 'plugin')
        setMaxChars('')
        setUserId(uid || '')
        setErr(''); setNote('')
        queryNode.current?.focus()
      }

      const runSingle = async (event) => {
        event.preventDefault()
        const text = query.trim()
        if (!text || composing.current || runningRef.current) return
        runningRef.current = true
        setBusy('inject'); setErr(''); setNote('')
        try {
          const body = { query: text, pipeline }
          if (userId) body.userId = userId
          if (pipeline === 'upstream' && topK !== '') body.topK = Number(topK)
          if (maxChars !== '') body.maxChars = Number(maxChars)
          const d = await call('/memory/inject', {
            method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body),
          })
          if (!d.result) throw new Error('后端未返回预览结果')
          const result = { ...d.result, query: text, pipeline, userId, requestKey }
          setRes(result)
          keepHist({ at: Date.now(), query: text, pipeline, userId, ms: result.elapsedMs, chars: result.contextChars,
            injected: (result.injected || []).length })
        } catch (e) { setErr(e.message) }
        finally { runningRef.current = false; setBusy('') }
      }

      const startBattery = async (set) => {
        if (runningRef.current) return
        runningRef.current = true
        setFailedOnly(false)
        setBusy('battery'); setErr(''); setNote(''); setRun(null); cancelRef.current = false
        let items = []
        try {
          const d = await call('/memory/battery?set=' + set)
          items = d.items || (Array.isArray(d) ? d : [])
        } catch (e) { setErr(e.message); runningRef.current = false; setBusy(''); return }
        if (!items.length) {
          setErr('没有读到回归题库'); runningRef.current = false; setBusy(''); return
        }
        const startedAt = Date.now()
        const rows = []
        let ok = 0, chars = 0, ms = 0
        setRun({ set: set, total: items.length, done: 0, rows: [], running: true, startedAt: startedAt })
        for (let i = 0; i < items.length; i++) {
          if (cancelRef.current) break
          const it = items[i]
          const row = { id: it.id, query: it.query, pass: false, err: '', ms: 0, chars: 0, injected: 0, miss: [] }
          try {
            const d = await call('/memory/inject', {
              method: 'POST', headers: { 'content-type': 'application/json' },
              body: JSON.stringify({ query: it.query, pipeline: 'plugin', ...(userId ? { userId } : {}) }),
            })
            const r = d.result
            if (!r || !Array.isArray(r.injected)) throw new Error('后端未返回可核对的召回结果')
            const hay = [r.context || ''].concat(r.injected || []).join('\n').toLowerCase()
            const injectedN = (r.injected || []).length
            const contains = (term) => hay.includes(String(term).toLowerCase())
            row.expected = it.want_hit || []
            row.actual = r.injected.slice()
            row.budget = r.maxChars ?? null
            row.embedding = r.embedding?.mode ?? null
            row.unexpected = (it.want_miss || []).filter(contains)
            if (set === 'negative') {
              row.pass = injectedN <= (it.expect?.maxInjected ?? 1) && !row.unexpected.length
              row.review = row.pass && injectedN > 0 && !!it.expect?.forbidPersonal
              if (row.review) row.pass = false
            } else {
              const want = it.want_hit || []
              row.miss = want.filter((term) => !contains(term))
              const matched = it.expect?.hitAll === true ? !row.miss.length : want.some(contains)
              row.pass = matched && !row.unexpected.length
            }
            row.ms = r.elapsedMs || 0; row.chars = r.contextChars || 0
            row.injected = injectedN; row.hits = (r.hits || []).length
            if (row.pass) ok++
            chars += row.chars; ms += row.ms
          } catch (e) { row.err = e.message }
          rows.push(row)
          setRun({ set: set, total: items.length, done: i + 1, rows: rows.slice(), running: true, startedAt: startedAt })
        }
        const done = rows.length
        const measured = rows.filter((row) => !row.err).length
        const summary = {
          set: set, ok: ok, total: done,
          review: rows.filter((row) => row.review).length,
          avgChars: measured ? Math.round(chars / measured) : null,
          avgMs: measured ? Math.round(ms / measured) : null,
          canceled: cancelRef.current, finishedAt: Date.now(),
        }
        setRun({ set: set, total: items.length, done: done, rows: rows.slice(), running: false, startedAt: startedAt, summary: summary })
        if (done) keepHist({
          at: Date.now(), battery: set, ok, total: done,
          avgChars: summary.avgChars, avgMs: summary.avgMs, pipeline: 'plugin',
          embedding: [...new Set(rows.map((row) => row.embedding).filter(Boolean))],
          budgets: [...new Set(rows.map((row) => row.budget).filter((budget) => budget != null))],
        })
        runningRef.current = false
        setBusy('')
      }

      const exportRun = () => {
        if (!run) return
        try {
          const report = { ...run, pipeline: 'plugin', rows: run.rows.map(({ actual, ...row }) => row) }
          const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' })
          const a = document.createElement('a')
          a.href = URL.createObjectURL(blob)
          a.download = 'memory-lab-' + run.set + '-' + Date.now() + '.json'
          a.click()
          setTimeout(() => URL.revokeObjectURL(a.href), 1000)
        } catch (e) { setNote('导出失败：' + e.message) }
      }

      const renderMetrics = (r) => {
        const metrics = [
          [r.rawCount ?? r.candidates?.length, '检索候选'],
          [r.gateCount ?? r.injected?.length, '后端上下文'],
          [r.injected?.length, r.pipeline === 'plugin' ? '最终带入' : '后端生成'],
        ]
        return h('dl', { 'data-ma-x': 'metrics', 'data-ma-summary-metrics': '' },
          metrics.map(([value, label], i) => h('div', { key: label, 'data-ma-x': 'metric', 'data-final': i === 2 ? '' : undefined },
            h('dt', { 'data-ma-x': 'mcap' }, label),
            h('dd', { 'data-ma-x': 'mval' }, value == null ? '—' : value + ' 条'),
          )))
      }

      const renderHit = (x, i) => {
        const channels = [x.status ? '状态直取' : null, x.fts ? '全文' : null, x.associated ? '联想' : null]
        if (typeof x.vec === 'number') channels.push('向量 ' + x.vec.toFixed(3))
        const budget = x.injected === false ? '后端预算未采用'
          : (x.truncated ? '后端已截断' : (x.injected === true ? '已进入后端上下文' : null))
        const label = x.text || [x.entity, x.relation, x.value].filter(Boolean).join(' · ') || x.summary || x.name || '—'
        return h('article', { 'data-ma-x': 'previewHit', key: 'h' + i },
          h('div', { 'data-ma-x': 'itemTop' },
            h(MBadge, { tone: 'muted' }, MEMORY_KIND_LABEL[x.kind] || x.kind || '记忆'),
            h('span', { 'data-ma-x': 'id' }, '#' + (x.id ?? '—')),
            budget ? h('span', { 'data-ma-x': 'meta' }, budget) : null,
          ),
          h('p', null, label),
          h('div', { 'data-ma-x': 'meta' }, [
            typeof x.score === 'number' ? '综合分 ' + x.score.toFixed(3) : null, ...channels,
          ].filter(Boolean).join(' · ')),
        )
      }

      const renderBattery = () => {
        const baseMetrics = (baseline && (baseline.metrics || baseline)) || null
        const baseLine = baseMetrics ? h('div', { 'data-ma-x': 'meta' }, [
          '核心题历史基线' + (baseline.at ? ' · ' + baseline.at : ''),
          baseMetrics.hitAny ? '至少命中一项 ' + baseMetrics.hitAny : null,
          baseMetrics.hitAll ? '命中全部要求 ' + baseMetrics.hitAll : null,
        ].filter(Boolean).join(' · ')) : null
        if (!run) return busy === 'battery' ? h(LoadingState, { label: '正在读取回归题库' }) : baseLine
        const pct = run.total ? Math.round(run.done / run.total * 100) : 0
        return h('div', { style: { display: 'flex', flexDirection: 'column', gap: '8px' } },
          run.set === 'core' ? baseLine : null,
          h('div', { 'data-ma-x': 'prog', role: 'progressbar', 'aria-label': '回归进度',
            'aria-valuenow': run.done, 'aria-valuemin': 0, 'aria-valuemax': run.total }, h('span', { style: { width: pct + '%' } })),
          h('div', { 'data-ma-x': 'meta' }, (run.running ? '运行中 ' : (run.summary?.canceled ? '已停止 ' : '已完成 ')) + run.done + '/' + run.total),
          run.summary ? h('div', { 'data-ma-x': 'metrics' },
            h('div', { 'data-ma-x': 'metric' }, h('div', { 'data-ma-x': 'mval' }, run.summary.ok + '/' + run.summary.total), h('div', { 'data-ma-x': 'mcap' }, '通过')),
            h('div', { 'data-ma-x': 'metric' }, h('div', { 'data-ma-x': 'mval' }, run.summary.avgChars ?? '—'), h('div', { 'data-ma-x': 'mcap' }, '平均字符')),
            h('div', { 'data-ma-x': 'metric' }, h('div', { 'data-ma-x': 'mval' }, run.summary.avgMs ?? '—'), h('div', { 'data-ma-x': 'mcap' }, '平均 ms')),
            run.summary.review ? h('div', { 'data-ma-x': 'metric' }, h('div', { 'data-ma-x': 'mval' }, String(run.summary.review)), h('div', { 'data-ma-x': 'mcap' }, '待复核')) : null,
          ) : null,
          run.summary && run.rows.some((row) => !row.pass || row.review) ? h('label', { 'data-ma-x': 'previewActions' },
            h('input', { type: 'checkbox', checked: failedOnly, onChange: (e) => setFailedOnly(e.target.checked) }),
            '只看未通过和待复核') : null,
          run.rows.filter((row) => !failedOnly || !row.pass || row.review).map((row) => h('details', {
            'data-ma-x': 'brow', key: 'br' + row.id, 'data-ok': row.pass ? '' : row.review ? 'review' : 'no',
          },
            h('summary', null, h(MBadge, { tone: row.pass ? 'ok' : row.review ? 'warn' : 'err' },
              row.err ? '请求失败' : row.pass ? '通过' : row.review ? '待复核' : '未通过'), ' ', row.query),
            h('div', { 'data-ma-x': 'browBody' },
              h('div', { 'data-ma-x': 'meta' }, row.err || [
                row.ms + ' ms', row.chars + ' 字', '带入 ' + row.injected + ' 条',
                row.review ? '核对是否含个人信息' : null,
                row.expected?.length ? '预期证据 ' + row.expected.join('、') : null,
                row.miss?.length ? '缺少 ' + row.miss.join('、') : null,
                row.unexpected?.length ? '误带 ' + row.unexpected.join('、') : null,
              ].filter(Boolean).join(' · ')),
              row.actual?.length ? h('ul', { 'data-ma-x': 'injectedList' },
                row.actual.map((value, i) => h('li', { key: i }, value))) : null,
              h('button', { 'data-ma-btn': '', type: 'button', disabled: !!busy,
                onClick: () => fillQuery(row.query, 'plugin', userId) }, '填入预览'),
            ),
          )),
          !run.running ? h('div', { style: { display: 'flex', gap: '8px' } },
            h('button', { 'data-ma-btn': '', type: 'button', onClick: exportRun }, '导出 JSON'),
          ) : null,
        )
      }

      const renderResult = () => {
        if (busy === 'inject') return h(LoadingState, { label: '正在生成召回预览' })
        if (!res) return h(EmptyState, {
          title: err ? '预览未完成' : '还没有预览',
          description: err ? '可保留原问题再次预览。' : '预览结果会显示最终带入的记忆和检索明细。',
        })
        const hits = res.hits || []
        const candidates = res.candidates || []
        const plugin = res.pipeline === 'plugin'
        const injected = res.injected || []
        const rawCount = res.rawCount ?? res.candidates?.length
        const stale = res.requestKey !== requestKey || Boolean(err)
        const embedding = res.embedding
        let emptyHint = '本次召回没有生成可带入的记忆。'
        if (rawCount === 0 && !(res.afterGateCount > 0)) {
          emptyHint = '本次检索没有找到候选。'
        } else if (plugin && res.gateCount > 0) {
          emptyHint = '已有 ' + res.gateCount + ' 条写入后端上下文，最终整理后没有保留。'
        } else if (plugin && rawCount > 0 && res.afterGateCount === 0) {
          emptyHint = '找到 ' + rawCount + ' 条候选，相关性筛选后保留 0 条。'
        } else if (res.budgetSkipped > 0) {
          emptyHint = '有 ' + res.budgetSkipped + ' 条因当前字数上限未写入上下文。'
        }

        return h('section', { 'data-ma-x': 'preview', 'aria-label': stale ? '上次预览结果' : '预览结果' },
          h('div', { 'data-ma-x': 'previewHead' },
            h('div', { 'data-ma-x': 'block' },
              h('div', { 'data-ma-x': 'sectionTitle', role: 'status' }, injected.length
                ? (plugin ? '本次带入 ' : '后端生成 ') + injected.length + ' 条记忆'
                : plugin ? '本次未注入记忆' : '本次没有生成正文'),
              h('div', { 'data-ma-x': 'previewQuery' }, (stale ? '上次预览 · ' : '问题 · ') + res.query
                + (res.userId ? ' · 用户 ' + res.userId : '')
                + (stale ? (plugin ? ' · 会话召回' : ' · 后端预览') + (res.maxChars ? ' · ' + res.maxChars + ' 字上限' : '') : '')),
            ),
            stale ? h(MBadge, { tone: 'warn' }, '上次结果') : null,
          ),
          renderMetrics(res),
          embedding?.mode === 'hash' ? h('div', { 'data-ma-x': 'notice', 'data-tone': 'warn' },
            h('span', null, EMBEDDING_FALLBACK[embedding.reason] || '嵌入服务调用失败，本次使用本地降级检索。'),
            props.onOpenEmbedding ? h('button', { 'data-ma-btn': '', type: 'button', onClick: props.onOpenEmbedding }, '打开嵌入设置') : null,
          ) : null,
          injected.length ? h('ul', { 'data-ma-x': 'injectedList', 'aria-label': '最终带入的记忆' },
            injected.map((item, i) => h('li', { key: i }, item))) : h('div', { 'data-ma-x': 'previewActions' },
            h('p', { 'data-ma-x': 'previewQuery' }, emptyHint),
            props.onBrowseFacts ? h('button', { 'data-ma-btn': '', type: 'button',
              onClick: () => props.onBrowseFacts(res.query) }, '在事实库查找') : null),
          res.context ? h('details', { 'data-ma-x': 'disclosure' },
            h('summary', null, '完整上下文'),
            h('div', { 'data-ma-x': 'disclosureBody' },
              h('pre', { 'data-ma-x': 'previewText', tabIndex: 0, 'aria-label': '预览上下文' }, res.context),
              h('div', { 'data-ma-x': 'previewActions' },
                h('button', { 'data-ma-btn': '', type: 'button', onClick: async () => {
                  try { await navigator.clipboard.writeText(res.context); setNote('已复制上下文') }
                  catch { setNote('复制失败，可以选中文字手动复制。') }
                } }, '复制上下文')),
            ),
          ) : null,
          h('details', { key: res.requestKey, 'data-ma-x': 'disclosure' },
            h('summary', null, '检索明细'),
            h('div', { 'data-ma-x': 'disclosureBody' },
              h('div', { 'data-ma-x': 'meta' }, [
                embedding ? ({ cloud: '云端嵌入', local: '本地嵌入', hash: '本地降级' }[embedding.mode]) : null,
                embedding?.dimensions ? embedding.dimensions + ' 维' : null,
                res.afterGateCount != null ? '相关性筛选后 ' + res.afterGateCount + ' 条' : null,
                res.budgetSkipped > 0 ? '预算跳过 ' + res.budgetSkipped + ' 条' : null,
                res.contextChars != null ? res.contextChars + ' 字符' : null,
                res.elapsedMs != null ? res.elapsedMs + ' ms' : null,
              ].filter(Boolean).join(' · ')),
              hits.length ? h('div', { 'data-ma-x': 'block' },
                h('div', { 'data-ma-x': 'blockH' }, '后端命中（' + hits.length + '）'),
                h('div', { 'data-ma-x': 'hits' }, hits.map(renderHit)),
              ) : null,
              candidates.length ? h('details', { 'data-ma-x': 'disclosure' },
                h('summary', null, '候选详情（' + candidates.length + '）'),
                h('div', { 'data-ma-x': 'disclosureBody' }, candidates.slice(0, 50).map(renderHit)),
              ) : null,
              res.advisory ? h('div', { 'data-ma-x': 'block' },
                h('div', { 'data-ma-x': 'blockH' }, '后端提示'),
                h('pre', { 'data-ma-x': 'pre' }, res.advisory),
              ) : null,
              res.skills?.length ? h('div', { 'data-ma-x': 'block' },
                h('div', { 'data-ma-x': 'blockH' }, '技能命中'),
                h('pre', { 'data-ma-x': 'pre' }, JSON.stringify(res.skills, null, 2)),
              ) : null,
            ),
          ),
        )
      }

      const modeDescription = pipeline === 'upstream' ? '查看后端生成的上下文。'
        : recallConfig && (!recallConfig.enabled || !recallConfig.autoRecall)
          ? '会话自动召回已关闭。你仍可在这里手动预览。'
          : recallConfig?.autoRecallMode === 'keyword'
            ? '正式对话按触发词召回。这里按当前召回设置手动预览。'
            : '按当前会话召回设置手动预览。'

      return h('div', { 'data-ma-x': embedded ? 'embed' : 'root' },
        h('div', { 'data-ma-x': 'scroll' },
          h('form', { 'data-ma-x': 'previewForm', onSubmit: runSingle },
            h('label', { htmlFor: 'ma-preview-query', 'data-ma-x': 'sectionTitle' }, '召回预览'),
            h('div', { 'data-ma-x': 'previewInput' },
              h('input', {
                id: 'ma-preview-query', 'data-ma-x': 'search', ref: queryNode, type: 'search', value: query, maxLength: 2000,
                placeholder: '例如：我们上次决定用哪个数据库？', disabled: !!busy,
                onChange: (e) => setQuery(e.target.value),
                onCompositionStart: () => { composing.current = true },
                onCompositionEnd: () => { composing.current = false },
                onKeyDown: (event) => {
                  if (event.key === 'Enter' && (composing.current || event.nativeEvent.isComposing)) event.preventDefault()
                },
              }),
              h('button', { 'data-ma-btn': '', 'data-primary': '', type: 'submit', disabled: !!busy || !query.trim() },
                busy === 'inject' ? '预览中…' : '预览召回'),
            ),
            h('div', { 'data-ma-x': 'previewActions', 'data-ma-user-picker': '' },
              h('label', { style: { display: 'inline-flex', alignItems: 'center', gap: '6px', fontSize: '12px', color: 'var(--ma-muted)' } },
                '记忆库用户',
                h('select', {
                  'data-ma-in': '', value: userId, disabled: !!busy,
                  onChange: (e) => setUserId(e.target.value),
                },
                  h('option', { value: '' }, '跟随当前设置' + (currentUser ? '（' + currentUser + '）' : '')),
                  users.filter((u) => u && u.id && u.id !== currentUser).map((u) =>
                    h('option', { key: u.id, value: u.id },
                      (u.name && u.name !== u.id ? u.name + '（' + u.id + '）' : u.id)))))),
            h('div', { 'data-ma-x': 'meta' }, modeDescription),
            h('details', { 'data-ma-x': 'disclosure' },
              h('summary', null, '预览选项' + (userId ? ' · 用户 ' + userId : '')),
              h('div', { 'data-ma-x': 'previewOptions' },
                h('label', null, '召回路径',
                  h('select', { 'data-ma-in': '', value: pipeline, disabled: !!busy, onChange: (e) => setPipeline(e.target.value) },
                    h('option', { value: 'plugin' }, '会话自动召回'),
                    h('option', { value: 'upstream' }, '后端注入预览'))),
                pipeline === 'upstream' ? h('label', null, '候选数量',
                  h('input', { 'data-ma-in': '', type: 'number', min: 1, max: 50, step: 1, value: topK, disabled: !!busy,
                    onChange: (e) => setTopK(e.target.value) })) : null,
                h('label', null, '上下文字数上限',
                  h('input', { 'data-ma-in': '', type: 'number', min: 50, max: 20000, step: 1, placeholder: '使用默认值',
                    value: maxChars, disabled: !!busy, onChange: (e) => setMaxChars(e.target.value) })),
              ),
            ),
            err ? h('div', { 'data-ma-x': 'inlineError', role: 'alert' }, err) : null,
            h('div', { 'data-ma-x': 'meta', role: 'status' }, note),
          ),
          renderResult(),
          baseline ? h('details', { 'data-ma-x': 'disclosure' },
            h('summary', null, '回归测试'),
            h('div', { 'data-ma-x': 'disclosureBody' },
              h('div', { 'data-ma-x': 'previewActions' },
                h('button', { 'data-ma-btn': '', type: 'button', disabled: !!busy, onClick: () => startBattery('core') }, '运行核心 14 题'),
                h('button', { 'data-ma-btn': '', type: 'button', disabled: !!busy, onClick: () => startBattery('negative') }, '运行负例 8 题'),
                busy === 'battery' ? h('button', { 'data-ma-btn': '', type: 'button', onClick: () => {
                  cancelRef.current = true
                  setNote('当前请求结束后停止剩余测试')
                } }, '停止剩余测试') : null,
              ),
              renderBattery(),
            ),
          ) : null,
          hist.length ? h('details', { 'data-ma-x': 'disclosure' },
            h('summary', null, '本机预览记录'),
            h('div', { 'data-ma-x': 'disclosureBody' },
              h('div', { 'data-ma-x': 'previewActions' },
                h('button', { 'data-ma-btn': '', type: 'button', disabled: !!busy, onClick: clearHistory }, '清除记录')),
              hist.map((x, i) => x.battery
                ? h('div', { 'data-ma-x': 'historyRow', key: 'hi' + i },
                  (x.battery === 'negative' ? '负例回归' : '核心回归') + ' · ' + x.ok + '/' + x.total,
                  h('span', { 'data-ma-x': 'meta' }, fmtTime(x.at)))
                : h('button', { 'data-ma-x': 'historyRow', key: 'hi' + i, type: 'button', disabled: !!busy,
                  onClick: () => fillQuery(x.query, x.pipeline, x.userId) },
                  h('span', null, cut(x.query, 80)),
                  h('span', { 'data-ma-x': 'meta' }, fmtTime(x.at) + (x.injected == null ? '' : ' · ' + x.injected + ' 条')
                    + (x.userId ? ' · ' + x.userId : '')))),

            ),
          ) : null,
        ),
      )
    }

    const workspaceUrl = (operation, sessionId, scope, params = {}) =>
      operation + '?' + new URLSearchParams({ session: sessionId, scope, ...params })
    const workspacePost = (path, body) => call(path, {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body),
    })
    const receiptLabel = (value) => ({
      saved: '已保存', empty: '没有需要长期保存的内容', skipped: '没有可提交的内容',
      queued: '待分析', running: '正在分析', failed: '自动记忆没有完成',
    })[value.status] || value.status
    const receiptProblem = (code) => ({
      QUEUE_FULL: '后台队列已满',
      MODEL_UNAVAILABLE: '维护模型不可用，请检查记忆库设置',
      MODEL_OUTPUT: '维护模型返回的格式有误',
      WORKSPACE_UNSUPPORTED: '当前外部后端需要升级',
      TIMEOUT: '后台请求超时',
    })[code] || '请检查记忆库设置'

    function SaveMemoryAction({ sessionId, messageId }) {
      const [form, setForm] = useState(null)
      const [busy, setBusy] = useState(false)
      const [notice, setNotice] = useState('')
      const dialog = useRef(null)
      useEffect(() => {
        if (form && dialog.current && !dialog.current.open) dialog.current.showModal()
      }, [Boolean(form)])
      if (!sessionId || !messageId) return null
      const url = (path, scope = 'global', params) => workspaceUrl('/memory/workspace/' + path, sessionId, scope, params)
      const begin = async () => {
        const selected = typeof window.getSelection === 'function' ? window.getSelection()?.toString().trim() : ''
        setBusy(true)
        setNotice('')
        try {
          const [message, data] = await Promise.all([
            call(url('message', 'global', { message: messageId })), call(url('status', 'global')),
          ])
          setForm({ entity: '', relation: '', value: (selected && message.text.includes(selected) ? selected : message.text).slice(0, 700),
            scope: data.hasWorkspace ? 'workspace' : 'global', hasWorkspace: data.hasWorkspace,
            operationId: crypto.randomUUID() })
        } catch (error) { setNotice(error.message) } finally { setBusy(false) }
      }
      const submit = async (event) => {
        event.preventDefault()
        setBusy(true)
        setNotice('')
        try {
          const result = await workspacePost(url('save', form.scope), { ...form, messageId })
          const location = form.scope === 'workspace' ? result.workspace : '个人记忆'
          setNotice('已保存到' + location + ' · ' + result.items.map((item) =>
            '#' + item.id + (item.action === 'pending' ? '（待裁决）' : '')).join('、'))
          setForm(null)
        } catch (error) { setNotice(error.message) } finally { setBusy(false) }
      }
      const field = (key, label, maxLength, multiline = false) =>
        h('label', null, label, h(multiline ? 'textarea' : 'input', {
          'data-ma-in': '', value: form[key], required: true, maxLength, disabled: busy,
          onChange: (event) => setForm({ ...form, [key]: event.target.value }),
        }))
      return h(React.Fragment, null,
        h('button', { 'data-ma-btn': '', type: 'button', disabled: busy, onClick: begin }, '保存到记忆'),
        !form && notice ? h('span', { role: 'status', 'data-ma-x': 'meta' }, notice) : null,
        form ? h('dialog', { ref: dialog, 'data-ma-save-dialog': '', 'aria-label': '保存到记忆',
          onCancel: (event) => { if (busy) event.preventDefault(); else setForm(null) } },
          h('form', { 'data-ma-x': 'previewForm', onSubmit: submit },
            h('strong', null, '保存到记忆'),
            h('label', null, '保存范围', h('select', { 'data-ma-in': '', value: form.scope, disabled: busy,
              onChange: (event) => setForm({ ...form, scope: event.target.value }) },
              form.hasWorkspace ? h('option', { value: 'workspace' }, '当前工作区') : null,
              h('option', { value: 'global' }, '个人记忆'))),
            field('entity', '实体', 80), field('relation', '字段', 80), field('value', '要记下的内容', 700, true),
            notice ? h('div', { role: 'alert' }, notice) : null,
            h('div', { 'data-ma-x': 'previewActions' },
              h('button', { 'data-ma-btn': '', type: 'button', disabled: busy, onClick: () => setForm(null) }, '取消'),
              h('button', { 'data-ma-btn': '', type: 'submit', disabled: busy }, busy ? '保存中…' : '保存')))) : null)
    }

    function WorkspaceMemory({ ctx, sessionId }) {
      const [scope, setScope] = useState('workspace')
      const [status, setStatus] = useState(null)
      const [items, setItems] = useState([])
      const [offset, setOffset] = useState(0)
      const [total, setTotal] = useState(0)
      const [query, setQuery] = useState('')
      const [filter, setFilter] = useState('all')
      const [view, setView] = useState('facts')
      const [episode, setEpisode] = useState(null)
      const [detail, setDetail] = useState(null)
      const [origin, setOrigin] = useState(null)
      const [card, setCard] = useState(null)
      const [dateArgs, setDateArgs] = useState({ entity: '', relation: '', at: '' })
      const [history, setHistory] = useState(null)
      const [error, setError] = useState('')
      const [working, setWorking] = useState(false)
      const url = (operation, params = {}) => workspaceUrl('/memory/workspace/' + operation, sessionId, scope, params)
      const refresh = useRef(0)
      const [revision, setRevision] = useState(0)
      const reload = () => setRevision(++refresh.current)
      useEffect(() => {
        let alive = true
        const load = async () => {
          try {
            const global = await call(workspaceUrl('/memory/workspace/status', sessionId, 'global'))
            if (!alive) return
            if (!global.hasWorkspace && scope === 'workspace') { setScope('global'); return }
            const current = scope === 'global' ? global : await call(url('status'))
            if (alive) setStatus(current)
          } catch (e) { if (alive) setError(e.message) }
        }
        load()
        const interval = setInterval(load, 4000)
        return () => { alive = false; clearInterval(interval) }
      }, [sessionId, scope, revision])
      const workspaceReady = scope === 'global' || status?.hasWorkspace
      const lastReceipt = status?.receipts?.find((row) => row.receiptId)?.receiptId
      useEffect(() => {
        if (!workspaceReady) return
        let alive = true
        const request = view === 'lessons'
          ? call(url('episodes', { lessons: '1', q: query, status: 'all', limit: 30, offset }))
          : call(url('facts', { q: query, status: filter, offset }))
        request.then((result) => {
          if (alive) { setItems(result.items); setTotal(result.total) }
        }).catch((e) => { if (alive) setError(e.message) })
        if (scope === 'workspace' && status?.projectCards) {
          call(url('card')).then((result) => { if (alive) setCard(result.card) })
            .catch((e) => { if (alive) setError(e.message) })
        }
        return () => { alive = false }
      }, [sessionId, scope, revision, query, filter, offset, view, workspaceReady, lastReceipt, status?.projectCards])
      const perform = async (fn) => {
        setWorking(true); setError('')
        try { await fn() } catch (e) { setError(e.message) } finally { setWorking(false) }
      }
      const show = (id) => perform(async () => { setOrigin(null); setDetail(await call(url('fact', { id }))) })
      const loadHistory = (event) => {
        event.preventDefault()
        perform(async () => {
          const at = new Date(dateArgs.at)
          if (!Number.isFinite(at.getTime())) throw new Error('请选择日期与时间。')
          setHistory(await call(workspaceUrl('/memory/facts/at', sessionId, scope, { ...dateArgs, at: at.toISOString() })))
        })
      }
      return h('div', { 'data-ma-x': 'labBody' },
        h('div', { 'data-ma-x': 'previewForm' },
          h('div', { 'data-ma-x': 'previewActions' },
            h(MSeg, { value: scope, label: '记忆范围', onChange: (next) => {
              if (working || next === scope) return
              setScope(next); setStatus(null); setItems([]); setTotal(0); setDetail(null)
              setEpisode(null); setOrigin(null); setHistory(null); setError(''); setOffset(0)
            }, options: [
              ...(status?.hasWorkspace ? [{ value: 'workspace', label: status.workspace }] : []),
              { value: 'global', label: '个人记忆' },
            ] }),
            h(MSeg, { value: view, label: '记录类型', onChange: (next) => {
              if (working || next === view) return
              setView(next); setItems([]); setTotal(0); setDetail(null); setEpisode(null); setError(''); setOffset(0)
            }, options: [
              { value: 'facts', label: '事实' },
              { value: 'lessons', label: '失败与教训' },
            ] }),
            h('button', { 'data-ma-btn': '', type: 'button', onClick: reload }, '刷新')),
          error ? h('div', { role: 'alert', 'data-ma-x': 'inlineError' }, error) : null,
          h('div', { 'data-ma-x': 'previewActions' },
            h('input', { 'data-ma-in': '', 'aria-label': view === 'lessons' ? '搜索经历' : '搜索事实',
              placeholder: view === 'lessons' ? '搜索目标、原因、修复或教训' : '搜索事实',
              value: query, onChange: (event) => { setQuery(event.target.value); setOffset(0) } }),
            view === 'facts' ? h('select', { 'data-ma-in': '', 'aria-label': '事实状态', value: filter,
              onChange: (event) => { setFilter(event.target.value); setOffset(0) } },
              ...FACT_STATUS.map((entry) => h('option', { key: entry.value, value: entry.value }, entry.label))) : null),
          view === 'lessons'
            ? items.map((item) => h('button', { key: 'lesson-' + item.id, 'data-ma-x': 'historyRow', type: 'button',
              disabled: working, onClick: () => setEpisode(item),
              title: item.summary || '' },
            h('span', { 'data-ma-x': 'itemTop' },
              h('span', null, '#' + item.id + ' · '),
              h('span', { style: { color: item.outcome === 'failure' ? 'var(--dsw-alias-label-error,#e24b4a)' : undefined } },
                item.outcome === 'failure' ? '失败' : (item.outcome === 'success' ? '成功' : '部分成功')),
              item.lesson ? h('span', { 'data-ma-x': 'meta' }, ' · 有教训') : null),
            h('div', { 'data-ma-x': 'meta' }, cut(item.summary || item.goal || '—', 180))))
            : items.map((fact) => h('button', { key: fact.id, 'data-ma-x': 'historyRow', type: 'button', disabled: working,
              onClick: () => show(fact.id) }, fact.entity + ' · ' + fact.relation + ' · ' + cut(fact.value, 100),
            fact.status !== 'active' ? h(MBadge, { tone: fact.status === 'pending' ? 'warn' : 'muted' },
              statusLabel(fact.status)) : null)),
          !items.length ? h('div', { 'data-ma-x': 'meta' },
            status ? (view === 'lessons' ? '没有失败或教训记录' : '没有符合条件的记忆') : '正在读取范围…') : null,
          h('div', { 'data-ma-x': 'previewActions' },
            offset > 0 ? h('button', { 'data-ma-btn': '', type: 'button', onClick: () => setOffset(offset - 30) }, '上一页') : null,
            offset + 30 < total ? h('button', { 'data-ma-btn': '', type: 'button', onClick: () => setOffset(offset + 30) }, '下一页') : null)),
        episode ? h('section', { 'data-ma-x': 'previewForm' },
          h('div', { 'data-ma-x': 'previewActions' },
            h('strong', null, '经历 #' + episode.id),
            h('button', { 'data-ma-btn': '', type: 'button', onClick: () => setEpisode(null) }, '关闭')),
          h('div', { 'data-ma-x': 'meta' },
            (episode.outcome === 'failure' ? '失败' : (episode.outcome === 'success' ? '成功' : '部分成功'))
              + ' · ' + fmtTime(episode.createdAt)),
          episode.summary ? h('div', null, episode.summary) : null,
          episode.goal ? h('div', null, h('strong', null, '目标：'), episode.goal) : null,
          episode.cause ? h('div', null, h('strong', null, '原因：'), episode.cause) : null,
          episode.fix ? h('div', null, h('strong', null, '怎么修的：'), episode.fix) : null,
          episode.lesson ? h('div', null, h('strong', null, '下次该怎么做：'), episode.lesson) : null,
          episode.context ? h('div', null, h('strong', null, '原话：'), h('pre', { style: { whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' } }, episode.context)) : null,
          episode.origins?.length ? h('div', { 'data-ma-x': 'meta' },
            '来源事件：' + episode.origins.map((origin) => '会话 ' + origin.sessionId + ' #' + origin.seq).join('、')) : null) : null,
        detail ? h('section', { 'data-ma-x': 'previewForm' },
          h('strong', null, detail.fact.entity + ' · ' + detail.fact.relation),
          h('div', null, detail.fact.value),
          h('div', { 'data-ma-x': 'meta' },
            statusLabel(detail.fact.status) + ' · ' + fmtTime(detail.fact.validFrom)
              + (detail.fact.validTo ? ' 至 ' + fmtTime(detail.fact.validTo) : '')),
          ['active', 'pending', 'archived'].includes(detail.fact.status) ? h('button', {
            'data-ma-btn': '', type: 'button', disabled: working, onClick: () => perform(async () => {
              await workspacePost(url('archive'), { id: detail.fact.id, restore: detail.fact.status === 'archived' })
              setDetail(await call(url('fact', { id: detail.fact.id }))); reload()
            }),
          }, detail.fact.status === 'archived' ? '恢复' : '归档') : null,
          (detail.conflicts || []).filter((c) => c.status === 'pending').map((c) =>
            h('div', { key: c.conflictId, 'data-ma-x': 'previewActions' },
              h('span', null, '冲突 #' + c.conflictId + ' · 事实 #' + c.oldId + ' 与 #' + c.newId),
              ...conflictActions(c).map(([resolution, [label, consequence]]) => h('button', {
                key: resolution, 'data-ma-btn': '', type: 'button', disabled: working,
                title: consequence,
                onClick: () => perform(async () => {
                  const result = await workspacePost(url('conflict'), { id: c.conflictId, resolution })
                  if (result.status === 'pending') throw new Error(result.evidence || '尚未获得足够证据')
                  setDetail(await call(url('fact', { id: detail.fact.id }))); reload()
                }),
              }, label)))),
          (detail.originEvents || []).map((event) => h('button', {
            key: event.sessionId + '/' + event.seq, 'data-ma-btn': '', type: 'button', disabled: working,
            onClick: () => perform(async () => setOrigin(await call(url('source', {
              id: detail.fact.id, source: event.sessionId, seq: event.seq,
            })))),
          }, '查看原话 · 事件 #' + event.seq)),
          !(detail.originEvents || []).length && detail.sources?.length ? h('div', { 'data-ma-x': 'meta' },
            '本地情景来源 ' + detail.sources.join('、')) : null,
          origin ? h('div', { 'data-ma-x': 'block' },
            h('div', { 'data-ma-x': 'meta' }, (origin.role === 'user' ? '用户原话' : '助手回复') + ' · 事件 #' + origin.seq),
            h('pre', { style: { whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' } }, origin.text),
            ctx?.get?.('uiWorkspace', false)?.openSession ? h('button', { 'data-ma-btn': '', type: 'button',
              onClick: () => ctx.get('uiWorkspace', false).openSession(origin.sessionId) }, '打开来源会话') : null) : null,
          detail.versions?.length ? h('details', null, h('summary', null, '版本记录'),
            detail.versions.map((v) => h('div', { key: v.id, 'data-ma-x': 'meta' },
              fmtTime(v.createdAt) + ' · ' + (v.before?.value || '—') + ' → ' + (v.after?.value || '—')))) : null) : null,
        h('form', { 'data-ma-x': 'previewForm', onSubmit: loadHistory },
          h('strong', null, '查当时有效值'),
          ...[['entity', '实体', 'text'], ['relation', '字段（可选）', 'text'], ['at', '当时的本地时间', 'datetime-local']]
            .map(([key, label, type]) => h('label', { key }, label, h('input', {
              'data-ma-in': '', type, required: key !== 'relation', value: dateArgs[key],
              onChange: (event) => setDateArgs({ ...dateArgs, [key]: event.target.value }),
            }))),
          h('button', { 'data-ma-btn': '', type: 'submit', disabled: working || !workspaceReady }, '查询历史有效值'),
          history ? history.items.length ? history.items.map((row) => h('button', {
            key: row.id, 'data-ma-x': 'historyRow', type: 'button', onClick: () => show(row.id),
          }, row.entity + ' · ' + row.relation + ' · ' + row.value,
          h('span', { 'data-ma-x': 'meta' }, '生效于 ' + fmtTime(row.valid_from)
            + (row.valid_to ? ' · 失效于 ' + fmtTime(row.valid_to) : ''))))
            : h('div', { role: 'status' }, '该时间点没有已记录的有效值') : null),
        h('section', { 'data-ma-x': 'previewForm' }, h('strong', null, '本会话记忆回执'),
          status?.receipts?.length ? status.receipts.map((receipt) =>
            h('div', { key: receipt.receiptId || receipt.turn, 'data-ma-x': 'block' },
              h('div', null, (receipt.turn != null ? '第 ' + receipt.turn + ' 轮 · ' : '') + receiptLabel(receipt)
                + (receipt.code ? '（' + receiptProblem(receipt.code) + '）' : '')),
              (receipt.items || []).map((item) => {
                const isLesson = item.episodeId != null
                return h('button', {
                  key: item.id ?? item.episodeId, 'data-ma-x': 'historyRow', type: 'button',
                  onClick: isLesson
                    ? () => setEpisode({ ...item, id: item.episodeId, createdAt: item.createdAt || null })
                    : () => show(item.id),
                }, isLesson
                  ? '经历 #' + item.episodeId + ' · ' + (item.outcome === 'failure' ? '失败' : '成功')
                  : item.entity + ' · ' + item.relation + (item.action === 'pending' ? ' · 待裁决' : ''))
              })))
            : h('span', { 'data-ma-x': 'meta' }, status?.autoMemory ? '暂无自动记忆记录' : '自动记忆已关闭或状态未就绪')),
        scope === 'workspace' && status?.projectCards ? h('section', { 'data-ma-x': 'previewForm' },
          h('strong', null, '项目卡片（实验）'),
          h('button', { 'data-ma-btn': '', type: 'button', disabled: working,
            onClick: () => perform(async () => setCard((await workspacePost(url('card'), {})).card)) }, '更新项目资料'),
          card ? h(React.Fragment, null, h('div', { 'data-ma-x': 'meta' }, '更新于 ' + fmtTime(card.updatedAt)),
            (card.documents || []).map((doc) => h('div', { key: doc.path }, doc.path + ' · ' + doc.headings.join(' / '))),
            (card.facts || []).map((fact) => h('button', { key: fact.id, 'data-ma-x': 'historyRow',
              type: 'button', onClick: () => show(fact.id) }, fact.entity + ' · ' + fact.relation + ' · ' + fact.value)))
            : h('span', { 'data-ma-x': 'meta' }, '首次更新会读取常见项目说明的标题。')) : null)
    }

    return {
      inject: ['slots'],
      apply(ctx) {
        const style = document.createElement('style')
        style.setAttribute('data-plugin-css', NS)
        style.textContent = CSS + EXPLORER_CSS + WORKFLOW_CSS
        document.head.appendChild(style)
        ctx.effect(() => () => style.remove(), `${NS}: styles`)

        const slots = ctx.get('slots', false)
        if (!slots) return

        slots.inject('settings.section', () => slots.register(
          { name: 'settings.section', id: NS, order: 35, label: '记忆库' },
          () => h(ViewBoundary, null, h(Panel, { ctx })),
        ))

        // 会话页顶部只保留一个页签「记忆库」：浏览与测试台在同一页内切换，
        // 避免顶部页签栏被两个插件视图挤满（测试台仍是一等公民，只是收进二级）。
        // 视图组件拿不到别的插件的数据，全部走本插件自己的 /api/memory-agent/memory/*。
        slots.inject('conversation.view', () => slots.register(
          { name: 'conversation.view', id: 'memory', order: 20, label: '记忆库',
            inject: (sessionId) => ({ sessionId: typeof sessionId === 'string' ? sessionId : '' }) },
          ({ sessionId } = {}) => h(ViewBoundary, null, h(MemoryView, { ctx, sessionId })),
        ))

        slots.inject('conversation.chat.assistant-actions', () => {
          if (slots.spec?.('conversation.chat.assistant-actions')?.kind !== 'list') return
          return slots.register({ name: 'conversation.chat.assistant-actions', id: 'memory-save', order: 92,
            inject: (sessionId) => ({ sessionId: typeof sessionId === 'string' ? sessionId : '' }) }, SaveMemoryAction)
        })

        slots.inject('plugins.bundle.config', () => slots.register(
          { name: 'plugins.bundle.config', key: NS },
          (props) => ((props && props.view === 'summary')
            ? h('span', null, '跨会话记忆 · 自动召回')
            : h('div', { 'data-ma-sec': '' },
              h('div', { 'data-ma-note': '' }, '完整配置在「设置 → 记忆库」：总开关、自动召回、模型通道、维护命令都在那里。'),
              h('div', { 'data-ma-note': '' }, '这一行只作为插件菜单里的入口，避免两处表单互相打架。'),
            )),
        ))
      },
    }
  },
})
