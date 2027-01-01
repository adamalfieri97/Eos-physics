# Excel optical-constant files (nkLoader's pandas.read_excel paths), loaded with `using XLSX`.
module EosOpticsXLSXExt

using EosOptics, XLSX

_float(v) = v === missing || v === nothing ? NaN : Float64(v)

# first sheet, header row -> column, like pandas.read_excel(path)
function EosOptics._xlsx_table(path::AbstractString)
    t = XLSX.readtable(path, first(XLSX.sheetnames(XLSX.readxlsx(path))))
    return Dict{String,Vector{Float64}}(String(l) => _float.(c) for (l, c) in zip(t.column_labels, t.data))
end

end
