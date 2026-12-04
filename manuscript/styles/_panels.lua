-- Panel letters of built figures, read from output/_panels.yml (written by fbuild):
--   {{< panel 2 bootstrap_kl >}}                  -> a
--   {{< panel 2 bootstrap_kl bootstrap_selec >}}  -> a–c
--   {{< fig 2 bootstrap_kl >}}                    -> Figure 2a (cross-reference)
--   {{< fig S_scan_outliers >}}                   -> Figure S1
-- Main figure N is labeled #fig-figure-N, supplement S_<name> #suppfig-<name>.
local str = pandoc.utils.stringify

local function letters(args, meta)
  if #args < 2 then return "" end
  local figure = str(args[1])
  local panels = meta["fig" .. figure]
  local function letter(name)
    local l = panels and panels[name]
    if l then return str(l) end
    quarto.log.warning("No panel letter for figure " .. figure .. " panel " .. name)
    return "??"
  end
  local first, last = letter(str(args[2])), letter(str(args[#args]))
  return first == last and first or first .. "–" .. last
end

local function label(figure)
  local supp = figure:match("^S_(.+)$")
  if supp then return "suppfig-" .. (supp:gsub("_", "-")) end
  return "fig-figure-" .. figure
end

return {
  panel = function(args, kwargs, meta)
    return pandoc.Str(letters(args, meta))
  end,
  fig = function(args, kwargs, meta)
    local id = label(str(args[1]))
    -- Typst would read a letter right after @label as part of the label
    local ref = quarto.doc.is_format("typst")
        and pandoc.RawInline("typst", "#ref(<" .. id .. ">)")
        or pandoc.Cite({ pandoc.Str("@" .. id) }, { pandoc.Citation(id, "NormalCitation") })
    return pandoc.Inlines({ ref, pandoc.Str(letters(args, meta)) })
  end,
}
