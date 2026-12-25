class Solution {
private:
    void dfs(vector<vector<int>>& land, vector<vector<bool>>& visited, int i, int j, int m, int n, int& r2, int& c2) {
        if (i >= m || i < 0 || j >= n || j < 0 || visited[i][j] || land[i][j] == 0) {
            return;
        }

        visited[i][j] = true;

        r2 = max(i, r2);
        c2 = max(j, c2);

        dfs(land, visited, i+1, j, m, n, r2, c2);
        dfs(land, visited, i-1, j, m, n, r2, c2);
        dfs(land, visited, i, j+1, m, n, r2, c2);
        dfs(land, visited, i, j-1, m, n, r2, c2);
    }
public:
    vector<vector<int>> findFarmland(vector<vector<int>>& land) {
        vector<vector<int>> ans;
        int m = land.size();
        int n = land[0].size();
        vector<vector<bool>> visited(m, vector<bool>(n, false));
        
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                if (!visited[i][j] && land[i][j] != 0) {
                    int r2 = i;
                    int c2 = j;

                    dfs(land, visited, i, j, m, n, r2, c2);
                    ans.push_back({i, j, r2, c2});
                }
            }
        }

        return ans;
    }
};