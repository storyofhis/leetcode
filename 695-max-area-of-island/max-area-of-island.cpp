class Solution {
vector<vector<bool>> visited;
private: 
    void dfs(vector<vector<int>>& grid, int m, int n, int i, int j, int& curr) {
        if (i >= m || i < 0 || j >= n || j < 0 || visited[i][j] || grid[i][j] == 0) {
            return;
        }

        visited[i][j] = true;
        
        curr += 1;

        dfs(grid, m, n, i+1, j, curr);
        dfs(grid, m, n, i-1, j, curr);  
        dfs(grid, m, n, i, j+1, curr);
        dfs(grid, m, n, i, j-1, curr);      
    }
public:
    int maxAreaOfIsland(vector<vector<int>>& grid) {
        int m = grid.size();
        int n = grid[0].size();

        int ans = 0;

        visited = vector<vector<bool>>(m, vector<bool>(n, false));
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                int curr = 0;
                if (grid[i][j] == 1 && !visited[i][j]) {
                    dfs(grid, m, n, i, j, curr);
                }
                ans = max(ans, curr);
            }
        }
        return ans;
    }
};