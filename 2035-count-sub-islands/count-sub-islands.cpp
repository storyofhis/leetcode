class Solution {
vector<vector<bool>> visited;
private:
    void dfs(vector<vector<int>>& grid1, vector<vector<int>>& grid2, int m, int n,int i, int j, bool& isSub) { 
        if (i >= m || i < 0 || j >= n || j < 0 || visited[i][j] || grid2[i][j] == 0){
            return;
        }

        visited[i][j] = true;

        // sel ini ada di grid2 (daratan), jadi cek apakah juga daratan di grid1 -> apakah di baris dan kolom yang sama dengan grid2 itu ada air
        if (grid1[i][j] == 0) {
            isSub = false; // satu sel gagal -> seluruh pulau bukan sub-island
        }

        dfs(grid1, grid2, m, n, i + 1, j, isSub);
        dfs(grid1, grid2, m, n, i - 1, j, isSub);
        dfs(grid1, grid2, m, n, i, j + 1, isSub);
        dfs(grid1, grid2, m, n, i, j - 1, isSub);
    }

public:
    int countSubIslands(vector<vector<int>>& grid1, vector<vector<int>>& grid2) {
        int m = grid2.size();
        int n = grid2[0].size();
        visited = vector<vector<bool>>(m, vector<bool>(n, false));
        int ans = 0;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                if (grid2[i][j] == 1 && !visited[i][j]) {
                    bool isSub = true;
                    dfs(grid1, grid2, m, n, i, j, isSub);
                    if (isSub) ans += 1;
                }
            }
        }

        return ans;
    }
};