-- GitBook 公式统一用 $$；行间公式拆成独立块，代码块不受影响
-- 粗体/斜体输出为 HTML 标签：** 紧挨中文标点时不满足 CommonMark 的定界规则，会原样显示
local function split_display(el)
  local blocks, cur = {}, {}
  for _, x in ipairs(el.content) do
    if x.t == 'Math' and x.mathtype == 'DisplayMath' then
      if #cur > 0 then table.insert(blocks, el.t == 'Para' and pandoc.Para(cur) or pandoc.Plain(cur)); cur = {} end
      table.insert(blocks, pandoc.RawBlock('markdown', '$$\n' .. x.text .. '\n$$'))
    else
      table.insert(cur, x)
    end
  end
  if #blocks == 0 then return nil end
  if #cur > 0 then table.insert(blocks, el.t == 'Para' and pandoc.Para(cur) or pandoc.Plain(cur)) end
  return blocks
end

local function wrap(tag, el)
  local out = {pandoc.RawInline('markdown', '<' .. tag .. '>')}
  for _, x in ipairs(el.content) do table.insert(out, x) end
  table.insert(out, pandoc.RawInline('markdown', '</' .. tag .. '>'))
  return out
end

return {
  {Para = split_display, Plain = split_display},
  {Math = function(el) return pandoc.RawInline('markdown', '$$' .. el.text .. '$$') end},
  {Strong = function(el) return wrap('strong', el) end, Emph = function(el) return wrap('em', el) end},
}
